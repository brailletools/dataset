#!/usr/bin/env python3
"""
Turn local training outputs into the files published in models/, with no local
paths or user names in their metadata, and report both sets of SHA-256 values.

  detector .pt    the `git` record is set to None, and the absolute paths in
                  train_args and model.args (`data`, `project`, `save_dir`)
                  are made relative
  detector .onnx  the `description` metadata field is replaced
  classifier      both files are copied unchanged

The script exits with an error, and leaves no model files behind, if an output
still holds a local path or user name or if a tensor or initializer changed.
It never writes to models/: copy the files there after reviewing them.

Loading a .pt file runs pickle, which can execute code. Only give this script
files that you produced yourself.

Usage, from the root of this repository, with the sibling braille-training
checkout providing torch, ultralytics and onnx:

  ../braille-training/.pixi/envs/export/bin/python scripts/publish_models.py \\
      --run-dir ../retrain/box-shape --arm release \\
      --description "..." --out-dir "$TMPDIR/publish" --published-dir models
"""

import argparse
import getpass
import hashlib
import io
import pickletools
import re
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path, PureWindowsPath

REPO = Path(__file__).resolve().parent.parent
NAMES = ('cell_detector.pt', 'cell_detector.onnx',
         'cell_classifier.pt', 'cell_classifier.onnx')
PATH_KEYS = ('data', 'project', 'save_dir')

# Home directories, searched for in all bytes, including tensor data.
HOME_BYTES = re.compile(rb'/Users/|/home/|\\Users\\', re.IGNORECASE)
USER_IN_PATH = re.compile(rb'(?:/Users/|/home/|\\Users\\)([A-Za-z0-9._-]{3,})')
# Other machine-specific roots and drive letters, searched for in metadata strings.
LOCAL_ROOT = re.compile(
    r'(?<![\w.])/(?:Users|home|private|var|tmp|Volumes|mnt|opt|root|srv|workspace|content)/'
    r'|(?<![A-Za-z])[A-Za-z]:[\\/]')


class PublishError(Exception):
    pass


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def is_absolute(value):
    return value.startswith(('/', '~')) or PureWindowsPath(value).is_absolute()


# --- leak detection ---------------------------------------------------------

def parts(path):
    """(label, bytes) for the file and, for a torch zip archive, everything in it."""
    raw = Path(path).read_bytes()
    yield 'file bytes', raw
    if zipfile.is_zipfile(io.BytesIO(raw)):
        with zipfile.ZipFile(io.BytesIO(raw)) as archive:
            yield 'archive comment', archive.comment
            for info in archive.infolist():
                yield f'{info.filename} (name)', info.filename.encode() + b'\0' + info.comment
                yield info.filename, archive.read(info)


def local_user_names(inputs):
    """The current user, plus any user named in a home directory path in the inputs."""
    names = {getpass.getuser(), Path.home().name}
    for path in inputs:
        for _, data in parts(path):
            names.update(m.decode() for m in USER_IN_PATH.findall(data))
    return sorted((n for n in names if len(n) >= 3), key=len, reverse=True)


def redact(text, users):
    for user in users:
        text = re.sub(re.escape(user), '<user>', text, flags=re.IGNORECASE)
    return text


def pickle_strings(data):
    """Every string in a pickle, read from its opcodes without executing it."""
    for _, arg, _ in pickletools.genops(data):
        if isinstance(arg, bytes):
            arg = arg.decode('utf-8', 'replace')
        if isinstance(arg, str):
            yield arg


def onnx_strings(message, where=''):
    """(field name, string) for every string in an ONNX protobuf, except tensor data."""
    for field, value in message.ListFields():
        name = f'{where}.{field.name}' if where else field.name
        if field.type == field.TYPE_MESSAGE:
            for item in ([value] if hasattr(value, 'ListFields') else value):
                yield from onnx_strings(item, name)
        elif field.type in (field.TYPE_STRING, field.TYPE_BYTES) and field.name != 'raw_data':
            for item in ([value] if isinstance(value, (str, bytes)) else value):
                yield name, item.decode('utf-8', 'replace') if isinstance(item, bytes) else item


def find_leaks(path, users):
    """Descriptions of the local paths and user names in a model file (redacted)."""
    path = Path(path)
    found = []

    def report(where, what, text):
        found.append(f'{path.name}: {where}: {what}: {redact(text, users)[:160]!r}')

    for where, data in parts(path):
        match = HOME_BYTES.search(data)
        if match:
            report(where, 'home directory path', match.group().decode())
        lowered = data.lower()
        if any(user.lower().encode() in lowered for user in users):
            report(where, 'user name', '<user>')
        if where.endswith('.pkl'):
            for text in pickle_strings(data):
                if is_absolute(text) or LOCAL_ROOT.search(text):
                    report(where, 'absolute path in pickle', text)

    if path.suffix == '.pt' and not zipfile.is_zipfile(path):
        raise PublishError(f'{path.name} is not a torch zip archive, so it cannot be checked')
    if path.suffix == '.onnx':
        import onnx
        model = onnx.load(str(path), load_external_data=False)
        for field, text in onnx_strings(model):
            # Node and tensor names such as "/model.0/Conv" are not file paths, so a
            # leading slash only counts in free text.
            free_text = field.endswith(('metadata_props.value', 'doc_string',
                                        'external_data.value'))
            if LOCAL_ROOT.search(text) or (free_text and is_absolute(text)):
                report(field, 'absolute path', text)
    return found


# --- detector .pt -----------------------------------------------------------

def load_checkpoint(path):
    import torch
    return torch.load(path, map_location='cpu', weights_only=False)


def args_dicts(checkpoint):
    """(label, dict) for every set of training arguments stored in a checkpoint."""
    if isinstance(checkpoint.get('train_args'), dict):
        yield 'train_args', checkpoint['train_args']
    for key in ('model', 'ema'):
        args = getattr(checkpoint.get(key), 'args', None)
        if isinstance(args, dict):
            yield f'{key}.args', args


def relative_args(args):
    """A copy of the training arguments with the absolute paths in PATH_KEYS made relative."""
    result = dict(args)
    for key in PATH_KEYS:
        value = args.get(key)
        if not isinstance(value, str) or not is_absolute(value):
            continue
        path = PureWindowsPath(value)  # splits on both kinds of separator
        result[key] = path.name
        project = args.get('project')
        if key == 'save_dir' and isinstance(project, str):
            project = PureWindowsPath(project)
            if path.is_relative_to(project):
                result[key] = (PureWindowsPath(project.name) / path.relative_to(project)).as_posix()
    return result


def sanitize_detector_pt(src, dst):
    checkpoint = load_checkpoint(src)
    for _, args in list(args_dicts(checkpoint)):
        args.update(relative_args(args))
    if 'git' in checkpoint:
        checkpoint['git'] = None
    import torch
    torch.save(checkpoint, dst)


def tensor_bytes(tensor):
    return (str(tensor.dtype), tuple(tensor.shape),
            tensor.detach().cpu().contiguous().numpy().tobytes())


def storages(path):
    """The raw tensor storage records of a torch zip archive, by record number."""
    with zipfile.ZipFile(path) as archive:
        return {name.split('/', 1)[1]: archive.read(name) for name in archive.namelist()
                if name.split('/', 1)[1].startswith('data/')}


def compare_detector_pt(local, public):
    """
    Check that `public` differs from `local` only in what sanitizing is meant to
    change. Returns the number of tensors compared; raises PublishError otherwise.
    """
    a, b = load_checkpoint(local), load_checkpoint(public)
    problems = []
    count = 0
    if a.keys() != b.keys():
        problems.append('top-level keys differ')
    for key in ('model', 'ema'):
        x, y = a.get(key), b.get(key)
        if x is None or y is None:
            if x is not y:
                problems.append(f'{key} is present in only one file')
            continue
        xs, ys = x.state_dict(), y.state_dict()
        if list(xs) != list(ys):
            problems.append(f'{key}: tensor names differ')
            continue
        count += len(xs)
        problems += [f'{key}: tensor {name} differs' for name in xs
                     if tensor_bytes(xs[name]) != tensor_bytes(ys[name])]
        if str(x) != str(y):
            problems.append(f'{key}: module structure differs')
        for attribute in ('yaml', 'names', 'nc', 'save'):
            if getattr(x, attribute, None) != getattr(y, attribute, None):
                problems.append(f'{key}.{attribute} differs')
    if storages(local) != storages(public):
        problems.append('tensor storage records differ')
    expected = {label: relative_args(args) for label, args in args_dicts(a)}
    if expected != dict(args_dicts(b)):
        problems.append('training arguments differ beyond the relative paths')
    for key in a.keys() - {'model', 'ema', 'train_args', 'git'}:
        # optimizer and scaler states hold tensors; both are None in a finished checkpoint
        if key not in b or repr(a[key]) != repr(b[key]):
            problems.append(f'{key} differs')
    if b.get('git') is not None:
        problems.append('git record is not None')
    if problems:
        raise PublishError(f'{Path(public).name}: ' + '; '.join(problems[:10]))
    return count


# --- detector .onnx ---------------------------------------------------------

def sanitize_detector_onnx(src, dst, description):
    import onnx
    raw = Path(src).read_bytes()
    model = onnx.load_model_from_string(raw)
    if model.SerializeToString() != raw:
        raise PublishError('this onnx version does not re-serialize the input byte for byte')
    fields = [p for p in model.metadata_props if p.key == 'description']
    if len(fields) != 1:
        raise PublishError(f'expected one description field in the ONNX file, found {len(fields)}')
    fields[0].value = description
    Path(dst).write_bytes(model.SerializeToString())


def compare_detector_onnx(local, public):
    """Check that only the description differs. Returns the number of initializers."""
    import onnx
    a, b = onnx.load(str(local)), onnx.load(str(public))
    initializers = [t.SerializeToString() for t in a.graph.initializer]
    if initializers != [t.SerializeToString() for t in b.graph.initializer]:
        raise PublishError(f'{Path(public).name}: initializers differ')
    for model in (a, b):
        for prop in model.metadata_props:
            if prop.key == 'description':
                prop.value = ''
    if a.SerializeToString() != b.SerializeToString():
        raise PublishError(f'{Path(public).name}: differs beyond the description field')
    return len(initializers)


# --- command line -----------------------------------------------------------

def input_paths(args):
    inputs = {}
    arm = args.arm
    defaults = {
        'cell_detector.pt': f'detector/{arm}/weights/best.pt',
        'cell_detector.onnx': f'onnx-{arm}/cell_detector.onnx',
        'cell_classifier.pt': f'crops-{arm}/cell_classifier.pt',
        'cell_classifier.onnx': f'onnx-{arm}/cell_classifier.onnx',
    }
    for name in NAMES:
        path = getattr(args, name.replace('cell_', '').replace('.', '_'))
        if path is None:
            if args.run_dir is None:
                raise PublishError(f'give --run-dir, or a path for {name}')
            path = args.run_dir / defaults[name]
        if not path.is_file():
            raise PublishError(f'no input file for {name}')
        inputs[name] = path
    return inputs


def check_out_dir(out_dir, inputs, args):
    out_dir = out_dir.resolve()
    protected = [REPO / 'models', args.published_dir, args.run_dir]
    protected += [path.parent for path in inputs.values()]
    for folder in protected:
        # samefile, not string comparison: the file system may ignore case
        if folder is not None and any(p.exists() and p.samefile(folder)
                                      for p in (out_dir, *out_dir.parents)):
            raise PublishError('--out-dir must be outside models/, the published folder and '
                               'the training outputs')


def publish(args):
    inputs = input_paths(args)
    check_out_dir(args.out_dir, inputs, args)
    users = local_user_names(inputs.values())
    args.out_dir.mkdir(parents=True, exist_ok=True)
    # Remove results of an earlier run, so a failed run cannot leave them to be copied.
    for name in (*NAMES, 'sha256.md'):
        (args.out_dir / name).unlink(missing_ok=True)

    with tempfile.TemporaryDirectory(dir=args.out_dir) as staging:
        staged = {name: Path(staging) / name for name in NAMES}
        sanitize_detector_pt(inputs['cell_detector.pt'], staged['cell_detector.pt'])
        sanitize_detector_onnx(inputs['cell_detector.onnx'], staged['cell_detector.onnx'],
                               args.description)
        for name in ('cell_classifier.pt', 'cell_classifier.onnx'):
            shutil.copyfile(inputs[name], staged[name])

        leaks = [leak for name in NAMES for leak in find_leaks(staged[name], users)]
        if leaks:
            raise PublishError('local paths or user names remain in the outputs:\n  '
                               + '\n  '.join(leaks))
        tensors = compare_detector_pt(inputs['cell_detector.pt'], staged['cell_detector.pt'])
        initializers = compare_detector_onnx(inputs['cell_detector.onnx'],
                                             staged['cell_detector.onnx'])
        for name in ('cell_classifier.pt', 'cell_classifier.onnx'):
            if sha256(inputs[name]) != sha256(staged[name]):
                raise PublishError(f'{name}: copy differs from the local file')
        print(f'detector .pt: {tensors} tensors unchanged')
        print(f'detector .onnx: {initializers} initializers and the graph unchanged')
        print('classifier: both files byte-identical to the local ones')
        print('outputs: no local paths or user names found')
        for name in NAMES:
            staged[name].replace(args.out_dir / name)

    published = args.published_dir or args.out_dir
    if args.published_dir:
        check_published(args, inputs, users)
    rows = ['| File | Local SHA-256 | Published SHA-256 |', '| --- | --- | --- |']
    rows += [f'| `{name}` | `{sha256(inputs[name])}` | `{sha256(published / name)}` |'
             for name in NAMES]
    table = '\n'.join(rows) + '\n'
    (args.out_dir / 'sha256.md').write_text(table)
    print('\n' + table)


def check_published(args, inputs, users):
    """Check the files already published against the local ones and this run's outputs."""
    missing = [name for name in NAMES if not (args.published_dir / name).is_file()]
    if missing:
        raise PublishError(f'not in --published-dir: {", ".join(missing)}')
    problems = []
    for name in NAMES:
        public, output = args.published_dir / name, args.out_dir / name
        leaks = find_leaks(public, users)
        problems += leaks
        same = sha256(public) == sha256(output)
        print(f'published {name}: {"local paths or user names FOUND" if leaks else "clean"}; '
              f'{"same bytes as" if same else "bytes differ from"} this output')
        try:
            if name == 'cell_detector.pt':
                count = compare_detector_pt(inputs[name], public)
                print(f'published {name}: {count} tensors equal to the local ones, '
                      'metadata as expected')
            elif not same:
                problems.append(f'{name}: published file does not match this output')
        except PublishError as error:
            problems.append(str(error))
    if problems:
        raise PublishError('the published files failed the check:\n  ' + '\n  '.join(problems))


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--run-dir', type=Path, help='folder of training outputs')
    ap.add_argument('--arm', default='release', help='arm within --run-dir (default: release)')
    for name in NAMES:
        flag = name.replace('cell_', '').replace('.', '-')
        ap.add_argument(f'--{flag}', type=Path, help=f'local {name}, instead of the --run-dir one')
    ap.add_argument('--description', required=True,
                    help='new description for the detector ONNX metadata')
    ap.add_argument('--out-dir', type=Path, required=True, help='where to write the results')
    ap.add_argument('--published-dir', type=Path,
                    help='also check the published files in this folder, and take the '
                    'published SHA-256 values from them')
    return ap.parse_args(argv)


def main(argv=None):
    try:
        publish(parse_args(argv))
    except PublishError as error:
        sys.exit(f'error: {error}')


if __name__ == '__main__':
    main()
