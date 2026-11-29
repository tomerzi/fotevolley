"""Where every source frame of a rally shows in the short Design v12 film (pR.short.mp4), so the report can open the film
at the moment a number in the text is about. usage: python scripts/report/film_times.py R [R ...]; then --merge"""
import json, os, sys
sys.path.insert(0, 'scripts/video/design_v12')
D = 'data/analysis/report/film_times'
if sys.argv[1] == '--merge':
    out = {f[:-5]: json.load(open(f'{D}/{f}')) for f in sorted(os.listdir(D)) if f.endswith('.json')}
    json.dump(out, open('data/analysis/report/film_times.json', 'w'), separators=(',', ':')); print(len(out), 'rallies')
else:
    import shorten
    for R in map(int, sys.argv[1:]):
        A, t = shorten.frame_times(R); json.dump({'A': A, 't': t}, open(f'{D}/{R}.json', 'w'), separators=(',', ':')); print(R, flush=True)
