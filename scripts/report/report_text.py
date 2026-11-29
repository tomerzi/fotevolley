"""Plain-text copy of the match report (no film, no charts), for pasting into other tools.
usage: python scripts/report/report_text.py   ->  coach_analysis/match_report_text.md"""
import re, html
h = open('coach_analysis/match_report_full.html').read()
h = re.sub(r'<(script|style|svg)[\s\S]*?</\1>', '', h); h = re.sub(r'<section id="video"[\s\S]*?</section>', '', h); h = re.sub(r'<details class="ev">[\s\S]*?</details></details>', '', h)
h = re.sub(r'<span class="tm">.*?</span>', '', h); h = re.sub(r'<span class="tn">(.*?)</span>', r'\n\1. ', h)
h = re.sub(r'<span class="t[vl]">(.*?)</span>', r'\1 ', h); h = re.sub(r'<span class="tx">(.*?)</span>', r'— \1\n', h)
h = re.sub(r'<span class="at">(.*?)</span>', r'\n\n### \1\n', h); h = re.sub(r'<span class="chip[^>]*>(.*?)</span>', r' [\1]', h)
h = re.sub(r'<h1[^>]*>', '\n# ', h); h = re.sub(r'<h2[^>]*>', '\n\n## ', h); h = re.sub(r'<h3[^>]*>', '\n\n### ', h)
h = re.sub(r'</t[dh]>', ' | ', h); h = re.sub(r'</tr>|<br\s*/?>|</p>|</li>|</div>|</figcaption>|</summary>|</a>|</h[123]>', '\n', h)
t = html.unescape(re.sub(r'<[^>]+>', '', h)); t = re.sub(r'[ \t]+', ' ', t); t = re.sub(r'\n\s*\n\s*\n+', '\n\n', t)
t = re.sub(r'ישראל(\d+)\nנקודות\n(\d+)ברזיל', r'תוצאה: ישראל \1 נקודות, ברזיל \2', t)
open('coach_analysis/match_report_text.md', 'w').write(t.strip() + '\n'); print('wrote coach_analysis/match_report_text.md', len(t))
