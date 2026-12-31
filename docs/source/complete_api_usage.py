from os import chdir
from pathlib import Path
from re import finditer
from sys import path as sys_path
from textwrap import dedent


def extract_blocks(path):

    text = path.read_text(encoding='utf-8-sig')
    pattern = r'(?ms)^\.\. code-block:: python[ \t]*\n(?:[ \t]*\n)*(.*?)(?=^\S|\Z)'

    for match in finditer(pattern, text):

        start = text.count('\n', 0, match.start(1)) + 1
        source = dedent(match.group(1))

        if not source.strip():
            raise ValueError(f'Empty code block detected: {start}.')

        yield start, source


def main():

    base_directory = Path(__file__).resolve().parent
    path = base_directory / 'api_reference' / 'complete_api_usage.rst'

    chdir(base_directory)
    sys_path.insert(0, str(base_directory.parents[1]))

    blocks = list(extract_blocks(path))

    if not blocks:
        raise ValueError('No code blocks found.')

    namespace = {'__name__': '__main__', '__file__': str(path)}

    for line, source in blocks:
        code = compile('\n' * (line - 1) + source, str(path), 'exec')
        exec(code, namespace)  # pylint: disable=exec-used


if __name__ == '__main__':
    main()
