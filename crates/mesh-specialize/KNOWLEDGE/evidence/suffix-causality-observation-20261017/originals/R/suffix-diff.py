# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
# How to run: python3 -B suffix-diff.py ROOT. Reports exact JSON differences only.
from pathlib import Path
import json
import sys

root = Path(sys.argv[1])
prior = json.loads((root.parent/'normalization-observation-20261017.5rdDoQ/depth1-off.json').read_text())
current = json.loads((root/'depth1-off.json').read_text())
del current['layer00_diagnostic']['report']['recurrence_operands']['report']['suffix_causality_control']
differences = []

def visit(pair, path: str) -> None:
    left,right = pair
    if left == right:
        return
    match left,right:
        case dict(),dict():
            for key in sorted(set(left)|set(right)):
                if key not in left or key not in right:
                    differences.append({'path':path+'/'+key,'prior':left.get(key),'current':right.get(key)})
                else:
                    visit((left[key],right[key]),path+'/'+key)
        case list(),list():
            if len(left) != len(right):
                differences.append({'path':path,'prior_length':len(left),'current_length':len(right)})
            for index,(a,b) in enumerate(zip(left,right)):
                visit((a,b),path+'/'+str(index))
        case _:
            differences.append({'path':path,'prior':left,'current':right})

visit((prior,current),'')
(root/'exact-prior-differences.json').write_text(json.dumps(differences,indent=2)+'\n')
print(json.dumps(differences,indent=2))
