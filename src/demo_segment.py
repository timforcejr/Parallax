"""Segment text using the project's Chinese preprocessing path."""
import argparse
import json
import sys

from preprocess_zh import normalize


def segment(zh):
    return normalize(zh).split()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', default='-', help='JSON array of strings, or - for stdin')
    parser.add_argument('--output', default='-', help='JSON array of token arrays, or - for stdout')
    args = parser.parse_args()
    with (open(args.input, encoding='utf-8') if args.input != '-' else _stream(sys.stdin)) as f:
        data = json.load(f)
    if not isinstance(data, list) or not all(isinstance(x, str) for x in data):
        parser.error('input must be a JSON array of strings')
    with (open(args.output, 'w', encoding='utf-8') if args.output != '-' else _stream(sys.stdout)) as f:
        json.dump([segment(x) for x in data], f, ensure_ascii=False)
        f.write('\n')


class _stream:
    def __init__(self, stream): self.stream = stream
    def __enter__(self): return self.stream
    def __exit__(self, *args): return False


if __name__ == '__main__':
    main()
