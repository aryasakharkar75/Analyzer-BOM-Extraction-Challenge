#!/usr/bin/env python3
"""Scores BOM-extraction submissions against the answer key.

  python score.py ANSWER_KEY_DIR SUBMISSION_DIR       full score (sets 1-4 core, set 6 hidden, set 5 bonus)
  python score.py --validate SUBMISSION_DIR           format check only (safe to give candidates)

A submission is one JSON file per PDF, named like the PDF: drawing-set-1.pdf -> drawing-set-1.json.
"""
import json, os, re, sys

CORE = ['drawing-set-1', 'drawing-set-2', 'drawing-set-3', 'drawing-set-4']
BONUS = ['drawing-set-5-scanned']
HIDDEN = ['drawing-set-6']       # never given to candidates; the evaluator runs their program on it


# ---------------------------------------------------------------- normalisation
def norm(s):
    if s is None:
        return None
    s = str(s).strip()
    if s in ('', '-', '–', 'N/A', 'n/a', 'NA'):
        return None
    s = s.replace('×', 'x').replace('⌀', 'Ø').replace('ø', 'Ø')
    s = re.sub(r'\s+', ' ', s).upper()
    return s


def num(q):
    if q is None:
        return None
    if isinstance(q, (int, float)):
        return float(q)
    s = str(q).strip().upper()
    if s in ('AR', 'A/R', 'AS REQ', 'AS REQD', 'AS REQUIRED'):
        return 'AR'
    if s in ('REF', 'REF.', 'REFERENCE'):
        return 'REF'
    m = re.match(r'^(\d+(?:[.,]\d+)?)', s)          # "2,5", "1 SET", "2 PAIRS"
    return float(m.group(1).replace(',', '.')) if m else None


def same_desc(truth, got):
    t, g = norm(truth), norm(got)
    if t == g:
        return True
    if not t or not g:
        return False
    tt, gt = t.split(), g.split()
    return all(w in gt for w in tt) and len(gt) - len(tt) <= 3


def same_qty(truth, got):
    a, b = num(truth), num(got)
    if isinstance(a, str) or isinstance(b, str):
        return a == b
    return a is not None and b is not None and abs(a - b) < 1e-6


# ---------------------------------------------------------------- validation
def validate(sub, name):
    errs = []
    if not isinstance(sub, dict) or not isinstance(sub.get('pages'), list):
        return [f"{name}: top level must be an object with a 'pages' list"]
    for p in sub['pages']:
        if not isinstance(p.get('page'), int):
            errs.append(f"{name}: every page needs an integer 'page'")
        for b in p.get('boms', []) or []:
            if not isinstance(b.get('rows'), list):
                errs.append(f"{name} p{p.get('page')}: each bom needs a 'rows' list")
                continue
            for r in b['rows']:
                for k in ('item', 'part_number', 'description', 'material', 'quantity'):
                    if k not in r:
                        errs.append(f"{name} p{p.get('page')}: row missing '{k}': {r}")
                        break
    return errs[:20]


# ---------------------------------------------------------------- scoring
def rows_by_page(doc):
    out = {}
    for p in doc.get('pages', []):
        rows = {}
        for b in p.get('boms', []) or []:
            for r in b.get('rows', []) or []:
                k = norm(r.get('item'))
                if k is not None and k not in rows:
                    rows[k] = r
        out[p['page']] = rows
    return out


def score_file(key, sub):
    T, S = rows_by_page(key), rows_by_page(sub)
    pages = sorted(T)
    tp = fp = fn = 0
    fields_ok = fields_total = 0
    per_field = {f: [0, 0] for f in ('part_number', 'description', 'material', 'quantity')}
    extra = {}
    page_ok = 0
    for pg in pages:
        t, s = T[pg], S.get(pg, {})
        page_ok += (len(t) > 0) == (len(s) > 0)
        for k, tr in t.items():
            fields_total += 4
            for f in per_field:
                per_field[f][1] += 1
            if k not in s:
                fn += 1
                continue
            tp += 1
            sr = s[k]
            checks = {
                'part_number': norm(tr['part_number']) == norm(sr.get('part_number')),
                'description': same_desc(tr['description'], sr.get('description')),
                'material': norm(tr['material']) == norm(sr.get('material')),
                'quantity': same_qty(tr['quantity'], sr.get('quantity')),
            }
            for f, ok in checks.items():
                fields_ok += ok; per_field[f][0] += ok
            for ek, ev in (tr.get('extra') or {}).items():
                if ek not in ('unit', 'level', 'weight_kg'):
                    continue
                got = (sr.get('extra') or {}).get(ek)
                e = extra.setdefault(ek, [0, 0]); e[1] += 1
                if ek == 'unit':
                    e[0] += norm(ev) == norm(got)
                else:
                    e[0] += same_qty(ev, got)
        fp += sum(1 for k in s if k not in t)
    prec = tp / (tp + fp) if tp + fp else (1.0 if not T else 0.0)
    rec = tp / (tp + fn) if tp + fn else 1.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    field_acc = fields_ok / fields_total if fields_total else 1.0
    page_acc = page_ok / len(pages) if pages else 1.0
    # assembly (stretch): per page, does any submitted BOM name the truth assembly?
    asm_ok = asm_tot = 0
    sp = {p['page']: p for p in sub.get('pages', [])}
    for p in key['pages']:
        for b in p['boms']:
            asm_tot += 1
            got = {norm(x.get('assembly')) for x in (sp.get(p['page'], {}).get('boms') or [])}
            asm_ok += norm(b['assembly']) in got
    # balloon cross-check (stretch): pages whose truth carries one; both lists must match exactly
    bal_ok = bal_tot = 0
    for p in key['pages']:
        bc = p.get('balloon_check')
        if bc is None:
            continue
        bal_tot += 1
        got = (sp.get(p['page'], {}) or {}).get('balloon_check') or {}
        ok = all({norm(x) for x in bc[k]} == {norm(x) for x in (got.get(k) or [])}
                 for k in ('rows_without_balloon', 'balloons_without_row'))
        bal_ok += ok
    total = 100 * (0.3 * f1 + 0.6 * field_acc + 0.1 * page_acc)
    return dict(score=round(total, 1), row_precision=round(prec, 3), row_recall=round(rec, 3), row_f1=round(f1, 3),
                field_accuracy=round(field_acc, 3), page_detection=round(page_acc, 3),
                fields={f: f"{a}/{b}" for f, (a, b) in per_field.items()},
                stretch_assembly=f"{asm_ok}/{asm_tot}",
                stretch_balloon_check=f"{bal_ok}/{bal_tot} pages",
                stretch_extras={k: f"{a}/{b}" for k, (a, b) in extra.items()})


def main():
    if len(sys.argv) == 3 and sys.argv[1] == '--validate':
        d = sys.argv[2]; bad = 0
        for stem in CORE + BONUS:
            f = os.path.join(d, stem + '.json')
            if not os.path.exists(f):
                print(f"missing  {stem}.json"); continue
            errs = validate(json.load(open(f)), stem)
            print(('OK       ' if not errs else 'PROBLEMS ') + stem + '.json')
            for e in errs:
                print('   ', e)
            bad += bool(errs)
        sys.exit(1 if bad else 0)
    if len(sys.argv) != 3:
        print(__doc__); sys.exit(2)
    kd, sd = sys.argv[1], sys.argv[2]
    core, hidden = [], []
    for stem in CORE + HIDDEN + BONUS:
        kf = os.path.join(kd, stem + '.json')
        if not os.path.exists(kf):
            continue
        key = json.load(open(kf))
        f = os.path.join(sd, stem + '.json')
        if not os.path.exists(f):
            res = dict(score=0.0, note='no submission file')
        else:
            sub = json.load(open(f))
            errs = validate(sub, stem)
            res = score_file(key, sub) if not errs else dict(score=0.0, note='invalid format', errors=errs)
        tag = 'BONUS ' if stem in BONUS else ('HIDDEN' if stem in HIDDEN else 'CORE  ')
        print(f"{tag} {stem}: {res['score']:5.1f}")
        for k, v in res.items():
            if k != 'score':
                print(f"        {k}: {v}")
        if stem in CORE:
            core.append(res['score'])
        if stem in HIDDEN:
            hidden.append(res['score'])
    c = sum(core) / len(core)
    print(f"\nCORE   (mean of sets 1-4): {c:.1f} / 100")
    if hidden:
        h = sum(hidden) / len(hidden)
        print(f"HIDDEN (set 6, never seen): {h:.1f} / 100")
        print(f"FINAL  = 0.6 x core + 0.4 x hidden = {0.6 * c + 0.4 * h:.1f} / 100")


if __name__ == '__main__':
    main()
