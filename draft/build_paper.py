"""Build the LNCS Word paper from paper_src.md, using the conference template's own styles.

Source markup (one block per line group, blank line = new paragraph):
    TITLE: ...            AUTHOR: ... (raw text)       ADDRESS: ...        ABSTRACT: ...      KEYWORDS: ...
    # Heading 1           ## Heading 2                 ### Run-in heading. text continues
    - bullet item         $$ equation text $$ (n)      @FIG path | width_in | caption
    Table: caption  followed by a markdown table (| a | b |, second row |---|)
    REF key: LNCS formatted reference                  cite in text with [@key] or [@key1;@key2]
    inline: **bold**, *italic*, ~sub~, ^sup^
Usage: python build_paper.py <template.docm> <paper_src.md> <out.docx>
"""
import sys, re, os, zipfile, shutil, html
from PIL import Image

TPL, SRC, OUT = sys.argv[1:4]
src = open(SRC, encoding='utf-8').read()
esc = lambda s: html.escape(s, quote=False)

# ---------------------------------------------------------------- references: number by first citation
REFS = dict(re.findall(r'^REF (\S+?):\s*(.+)$', src, re.M))
order = []
for grp in re.findall(r'\[(@[^\]]+)\]', src):
    for k in re.findall(r'@([\w\-]+)', grp):
        if k not in REFS: sys.exit(f"citation {k} has no REF entry")
        if k not in order: order.append(k)
unused = [k for k in REFS if k not in order]
if unused: print("WARNING uncited references (left out):", unused)
NUM = {k: i + 1 for i, k in enumerate(order)}
def cite(m):
    ns = sorted(NUM[k] for k in re.findall(r'@([\w\-]+)', m.group(1)))
    out, i = [], 0                                   # compress runs: 3,4,5 -> 3-5
    while i < len(ns):
        j = i
        while j + 1 < len(ns) and ns[j + 1] == ns[j] + 1: j += 1
        out.append(f"{ns[i]}–{ns[j]}" if j - i >= 2 else ', '.join(str(x) for x in ns[i:j + 1])); i = j + 1
    return '[' + ', '.join(out) + ']'
src = re.sub(r'\[(@[^\]]+)\]', cite, src)

# ---------------------------------------------------------------- inline runs
def runs(text, base=''):
    out = []
    for tok in re.split(r'(\*\*.+?\*\*|\*.+?\*|~[^~]+~|\^[^\^]+\^)', text):
        if not tok: continue
        rpr = base
        if tok.startswith('**'): tok, rpr = tok[2:-2], rpr + '<w:b/>'
        elif tok.startswith('*'): tok, rpr = tok[1:-1], rpr + '<w:i/>'
        elif tok.startswith('~'): tok, rpr = tok[1:-1], rpr + '<w:vertAlign w:val="subscript"/>'
        elif tok.startswith('^'): tok, rpr = tok[1:-1], rpr + '<w:vertAlign w:val="superscript"/>'
        out.append(f'<w:r>{"<w:rPr>" + rpr + "</w:rPr>" if rpr else ""}<w:t xml:space="preserve">{esc(tok)}</w:t></w:r>')
    return ''.join(out)
para = lambda style, body, ppr='': f'<w:p><w:pPr><w:pStyle w:val="{style}"/>{ppr}</w:pPr>{body}</w:p>'

# ---------------------------------------------------------------- figures
MEDIA = []
def figure(path, width_in, caption, n):
    w, h = Image.open(path).size; cx = int(float(width_in) * 914400); cy = int(cx * h / w)
    rid = f"rIdImg{len(MEDIA) + 1}"; MEDIA.append((rid, path))
    drawing = (f'<w:r><w:drawing><wp:inline distT="0" distB="0" distL="0" distR="0"><wp:extent cx="{cx}" cy="{cy}"/>'
               f'<wp:docPr id="{100 + n}" name="Figure {n}" descr="{esc(caption)}"/><wp:cNvGraphicFramePr><a:graphicFrameLocks xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" noChangeAspect="1"/></wp:cNvGraphicFramePr>'
               f'<a:graphic xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"><a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/picture">'
               f'<pic:pic xmlns:pic="http://schemas.openxmlformats.org/drawingml/2006/picture"><pic:nvPicPr><pic:cNvPr id="{100 + n}" name="fig{n}.png"/><pic:cNvPicPr/></pic:nvPicPr>'
               f'<pic:blipFill><a:blip r:embed="{rid}"/><a:stretch><a:fillRect/></a:stretch></pic:blipFill>'
               f'<pic:spPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="{cx}" cy="{cy}"/></a:xfrm><a:prstGeom prst="rect"><a:avLst/></a:prstGeom></pic:spPr></pic:pic></a:graphicData></a:graphic></wp:inline></w:drawing></w:r>')
    return (f'<w:p><w:pPr><w:keepNext/><w:spacing w:before="240" w:after="0"/><w:ind w:firstLine="0"/><w:jc w:val="center"/></w:pPr>{drawing}</w:p>'
            + para('figurecaption', f'<w:r><w:rPr><w:b/></w:rPr><w:t xml:space="preserve">Fig. {n}. </w:t></w:r>' + runs(caption)))

# ---------------------------------------------------------------- tables (LNCS booktabs look, 9 pt)
TEXT_W = 6918
def table(rows, caption, n):
    hdr, body = rows[0], rows[1:]; nc = len(hdr)
    vis = lambda t: len(re.sub(r'[*~^]', '', t.strip()))                     # width from visible text, not markup
    lens = [max(vis(r[c]) for r in rows) + 1.5 for c in range(nc)]
    sz = 17 if nc < 7 else 15                                                # 8.5 pt, 7.5 pt for wide tables
    widths = [int(TEXT_W * l / sum(lens)) for l in lens]; widths[-1] += TEXT_W - sum(widths)
    grid = ''.join(f'<w:gridCol w:w="{w}"/>' for w in widths)
    def cell(t, w, top, bot, bold, left):
        b = (f'<w:top w:val="single" w:sz="{top}" w:space="0" w:color="000000"/>' if top else '') + (f'<w:bottom w:val="single" w:sz="{bot}" w:space="0" w:color="000000"/>' if bot else '')
        return (f'<w:tc><w:tcPr><w:tcW w:w="{w}" w:type="dxa"/>{"<w:tcBorders>" + b + "</w:tcBorders>" if b else ""}</w:tcPr>'
                f'<w:p><w:pPr><w:spacing w:before="10" w:after="10"/><w:ind w:firstLine="0"/><w:jc w:val="{"left" if left else "center"}"/></w:pPr>{runs(t.strip(), f"<w:sz w:val=\"{sz}\"/><w:szCs w:val=\"{sz}\"/>" + ("<w:b/>" if bold else ""))}</w:p></w:tc>')
    trs = []
    for i, r in enumerate(rows):
        top = 12 if i == 0 else 0; bot = 6 if i == 0 else (12 if i == len(rows) - 1 else 0)
        trs.append('<w:tr><w:trPr><w:cantSplit/><w:jc w:val="center"/></w:trPr>' + ''.join(cell(r[c], widths[c], top, bot, i == 0, c == 0) for c in range(nc)) + '</w:tr>')
    return (para('tablecaption', f'<w:r><w:rPr><w:b/></w:rPr><w:t xml:space="preserve">Table {n}. </w:t></w:r>' + runs(caption), '<w:keepNext/>')
            + f'<w:tbl><w:tblPr><w:tblW w:w="{TEXT_W}" w:type="dxa"/><w:jc w:val="center"/><w:tblLayout w:type="fixed"/><w:tblCellMar><w:left w:w="57" w:type="dxa"/><w:right w:w="57" w:type="dxa"/></w:tblCellMar><w:tblLook w:val="0000"/></w:tblPr><w:tblGrid>{grid}</w:tblGrid>{"".join(trs)}</w:tbl>'
            + '<w:p><w:pPr><w:spacing w:before="0" w:after="0"/></w:pPr></w:p>')

# ---------------------------------------------------------------- blocks
body = []; prev = 'heading'; nfig = ntab = 0
blocks = [b.strip('\n') for b in re.split(r'\n\s*\n', re.sub(r'^REF .*$', '', src, flags=re.M))]
for b in blocks:
    if not b.strip() or b.lstrip().startswith('<!--'): continue
    lines = b.split('\n'); first = lines[0]
    if first.startswith('TITLE:'): body.append(para('papertitle', runs(first[6:].strip())))
    elif first.startswith('AUTHOR:'): body.append(para('author', runs(first[7:].strip())))
    elif first.startswith('ADDRESS:'):
        for l in lines: body.append(para('address', runs(l[8:].strip())))
    elif first.startswith('ABSTRACT:'):
        body.append(para('abstract', '<w:r><w:rPr><w:b/><w:bCs/></w:rPr><w:t xml:space="preserve">Abstract. </w:t></w:r>' + runs(' '.join(lines)[9:].strip()), '<w:spacing w:after="0"/><w:ind w:firstLine="0"/>'))
    elif first.startswith('KEYWORDS:'):
        body.append(para('keywords', '<w:r><w:rPr><w:b/><w:bCs/></w:rPr><w:t xml:space="preserve">Keywords: </w:t></w:r>' + runs(first[9:].strip())))
    elif first.startswith('## '): body.append(para('heading2', runs(first[3:]))); prev = 'heading'
    elif first.startswith('# '):
        body.append(para('heading1', runs(first[2:]), '<w:numPr><w:ilvl w:val="0"/><w:numId w:val="0"/></w:numPr>' if first[2:].strip() in ('References', 'Acknowledgements') else '')); prev = 'heading'
    elif first.startswith('### '):
        t = ' '.join(lines)[4:]; h, rest = t.split('. ', 1) if '. ' in t else (t, '')
        body.append(para('Titre3', runs(h + '.', '<w:rStyle w:val="heading3"/>') + runs(' ' + rest))); prev = 'p'
    elif first.startswith('- '):
        for item in re.split(r'\n(?=- )', b): body.append(para('bulletitem', runs(' '.join(item[2:].split('\n')))))
        prev = 'list'
    elif first.startswith('$$'):
        m = re.match(r'\$\$(.+?)\$\$\s*(\(\d+\))?', ' '.join(lines))
        body.append(para('equation', '<w:r><w:tab/></w:r>' + runs(m.group(1).strip()) + (f'<w:r><w:tab/><w:t>{m.group(2)}</w:t></w:r>' if m.group(2) else ''))); prev = 'eq'
    elif first.startswith('@FIG'):
        nfig += 1; pth, w, cap = [x.strip() for x in first[4:].split('|', 2)]
        body.append(figure(os.path.join(os.path.dirname(SRC), pth), w, cap, nfig)); prev = 'fig'
    elif first.startswith('Table:'):
        ntab += 1; rows = [[c for c in l.strip().strip('|').split('|')] for l in lines[1:] if l.strip() and not re.match(r'^\|?\s*-', l.strip())]
        rows = [[c.replace('\\vert', '|') for c in r] for r in rows]
        body.append(table(rows, first[6:].strip(), ntab)); prev = 'tab'
    else:
        body.append(para('p1a' if prev != 'p' else 'Normal', runs(' '.join(l.strip() for l in lines)))); prev = 'p'
# references
body.append(para('heading1', runs('References'), '<w:numPr><w:ilvl w:val="0"/><w:numId w:val="0"/></w:numPr>'))
for k in order: body.append(para('referenceitem', runs(REFS[k])))

# ---------------------------------------------------------------- assemble the package from the template
tmp = OUT + '.d'; shutil.rmtree(tmp, ignore_errors=True)
with zipfile.ZipFile(TPL) as z: z.extractall(tmp)
for f in ('word/vbaProject.bin', 'word/vbaData.xml', 'word/_rels/vbaProject.bin.rels'):
    if os.path.exists(f"{tmp}/{f}"): os.remove(f"{tmp}/{f}")
shutil.rmtree(f"{tmp}/customUI", ignore_errors=True); shutil.rmtree(f"{tmp}/word/charts", ignore_errors=True)
for root, _, files in os.walk(tmp):                  # template is untrusted input: no symlinks
    for f in files:
        if os.path.islink(os.path.join(root, f)): os.remove(os.path.join(root, f))
ct = open(f"{tmp}/[Content_Types].xml").read()
ct = ct.replace('application/vnd.ms-word.document.macroEnabled.main+xml', 'application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml')
ct = re.sub(r'<Default Extension="bin"[^>]*/>', '', ct); ct = re.sub(r'<Default Extension="ICO"[^>]*/>', '', ct)
ct = re.sub(r'<Override PartName="/word/(vbaData|charts/[^"]+)"[^>]*/>', '', ct); ct = re.sub(r'<Override PartName="/customUI[^"]*"[^>]*/>', '', ct)
if 'Extension="png"' not in ct: ct = ct.replace('<Default Extension="rels"', '<Default Extension="png" ContentType="image/png"/><Default Extension="rels"')
open(f"{tmp}/[Content_Types].xml", 'w').write(ct)
r = open(f"{tmp}/_rels/.rels").read(); open(f"{tmp}/_rels/.rels", 'w').write(re.sub(r'<Relationship [^>]*customUI[^>]*/>', '', r))
dr = open(f"{tmp}/word/_rels/document.xml.rels").read()
dr = re.sub(r'<Relationship [^>]*(vbaProject|charts/)[^>]*/>', '', dr)
os.makedirs(f"{tmp}/word/media", exist_ok=True)
for i, (rid, pth) in enumerate(MEDIA):
    shutil.copy(pth, f"{tmp}/word/media/fig{i + 1}.png")
    dr = dr.replace('</Relationships>', f'<Relationship Id="{rid}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" Target="media/fig{i + 1}.png"/></Relationships>')
open(f"{tmp}/word/_rels/document.xml.rels", 'w').write(dr)
doc = open(f"{tmp}/word/document.xml", encoding='utf-8').read()
sect = re.search(r'<w:sectPr.*?</w:sectPr>', doc[doc.rindex('<w:sectPr'):], re.S).group(0)
doc = doc[:doc.index('<w:body>') + 8] + ''.join(body) + sect + '</w:body></w:document>'
open(f"{tmp}/word/document.xml", 'w', encoding='utf-8').write(doc)
s = open(f"{tmp}/word/settings.xml").read(); open(f"{tmp}/word/settings.xml", 'w').write(re.sub(r'<w:attachedTemplate [^>]*/>', '', s))
if os.path.exists(OUT): os.remove(OUT)
with zipfile.ZipFile(OUT, 'w', zipfile.ZIP_DEFLATED) as z:
    for root, _, files in os.walk(tmp):
        for f in files:
            full = os.path.join(root, f); arc = os.path.relpath(full, tmp)
            z.write(full, arc)
shutil.rmtree(tmp)
words = len(re.sub(r'<[^>]+>', ' ', ''.join(body)).split())
print(f"wrote {OUT}: {len(order)} references, {nfig} figures, {ntab} tables, ~{words} words")
