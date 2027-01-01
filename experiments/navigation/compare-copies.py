"""Compare archived and regenerated files, allowing only varying row order in the first score table."""
from hashlib import sha256
from pathlib import Path
import json

root = Path(__file__).resolve().parent
def check(ok, item):
    if not ok:
        raise ValueError(f'Unexpected mismatch in {item}')

def checksum(path):
    return sha256(path.read_bytes()).hexdigest()

def compare():
    pairs = [('verified','verified-copy'), ('analysis','analysis-copy'),
             ('cross/production-check','cross/analysis-copy'),
             ('timing/production-check','timing/analysis-copy')]
    scorefile = 'verified/scores.csv'
    pointers = {'verified/audit.json':'scores_sha256', 'analysis/decision.json':'source_scores'}
    for given,generated in pairs:
        left, right = root / given, root / generated
        check(left.is_dir() and right.is_dir(), given)
        check(sorted(x.name for x in left.iterdir()) == sorted(x.name for x in right.iterdir()),given)
        for a in sorted(left.iterdir()):
            b = right / a.name
            key = a.relative_to(root).as_posix()
            if key == scorefile:
                x,y = [f.read_bytes().splitlines(keepends=True) for f in (a,b)]
                check(x[0] == y[0] and sorted(x[1:]) == sorted(y[1:]),key)
                print('Full rows match. First score table order identical:', x==y)
            elif key in pointers:
                x,y = [json.loads(f.read_text()) for f in (a,b)]
                k = pointers[key]
                check(x.pop(k) == checksum(root/scorefile),key)
                check(y.pop(k) == checksum(root/'verified-copy/scores.csv'),key)
                check(x==y,key)
            else:
                check(a.read_bytes() == b.read_bytes(), key)
        print('Matched',given)
    print('PASS. Every score row, mean, interval and decision was reproduced.')

if __name__ == '__main__':
    compare()
