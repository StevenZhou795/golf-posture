"""Reference-style vertical workflows with classified blue metadata callouts.

Detailed source nodes and dependencies stay in source_audit.json / README.
SVG and PNG are drawn from the same geometry and font metrics.
"""
import html
import json
import math

from PIL import Image, ImageDraw, ImageFont

from workflow_diagram_content import stages_for

INK, BLUE = '#111111', '#305575'
FONT = 'C:/Windows/Fonts/segoeui.ttf'


def pixel_wrap(value, font, width):
    lines, line = [], ''
    for word in value.split():
        candidate = (line + ' ' + word).strip()
        if line and font.getlength(candidate) > width:
            lines.append(line)
            line = word
        else:
            line = candidate
        while font.getlength(line) > width:
            cut = max(i for i in range(1, len(line)+1) if font.getlength(line[:i]) <= width)
            lines.append(line[:cut])
            line = line[cut:]
    return lines + ([line] if line else [])


def render(d, out, resolve):
    stages = stages_for(d.key)
    members = [member for stage in stages for member in stage['members']]
    assert len(members) == len(set(members)), (d.key, 'duplicate stage membership')
    assert set(members) == {n['id'] for n in d.nodes}, (d.key, 'incomplete stage membership')
    fonts = {size: ImageFont.truetype(FONT, size) for size in (20, 22, 26, 34)}
    width, center, main_width = 1560, 780, 400
    call_width, left, right = 470, 40, 1050
    y = 185
    for index, s in enumerate(stages):
        s['id'] = f'stage_{index+1}'
        label_width = 260 if s['shape'] == 'diamond' else main_width-60
        s['main_lines'] = [line for part in s['title'].split('\n') for line in pixel_wrap(part, fonts[26], label_width)]
        s['note_lines'] = [(line, True) for line in pixel_wrap(s['category'], fonts[22], call_width-44)]
        for bullet in s['notes']:
            s['note_lines'] += [(('• ' if i == 0 else '  ')+line, False)
                                for i, line in enumerate(pixel_wrap(bullet, fonts[22], call_width-64))]
        s['note_height'] = 34+len(s['note_lines'])*29
        s['main_height'] = max(88, 46+len(s['main_lines'])*34)
        if s['shape'] == 'diamond':
            s['main_height'] = max(180, math.ceil(len(s['main_lines'])*34*2.7))
        s['cy'] = y+max(s['note_height'], s['main_height'])/2
        s['note_x'] = left if s['side'] == 'left' else right
        y += max(s['note_height'], s['main_height'])+46
    height = int(y+48)
    im = Image.new('RGB', (width, height), 'white')
    draw = ImageDraw.Draw(im)
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img" aria-labelledby="{d.key}_title {d.key}_desc">',
           f'<title id="{d.key}_title">{html.escape(d.title)}</title>',
           f'<desc id="{d.key}_desc">Vertical workflow. Black arrows show summarized process order. Blue dashed callouts classify tools, evidence, metadata and outputs. Detailed dependencies are in the source audit.</desc>',
           '<style>text{font-family:Segoe UI,Arial,sans-serif}.card{cursor:pointer}.muted{opacity:.12}.selected .outline{stroke-width:5}.edge,.card{transition:opacity .1s}</style>',
           f'<rect width="{width}" height="{height}" fill="white"/>']

    def text(x, baseline, value, size=22, color=INK, anchor='start'):
        svg.append(f'<text x="{x}" y="{baseline}" font-size="{size}" text-anchor="{anchor}" fill="{color}">{html.escape(value)}</text>')
        draw.text((x, baseline), value, font=fonts[size], fill=color, anchor='ls' if anchor == 'start' else 'ms')

    def line(points, color=INK, dashed=False, closed=False):
        coords = ' '.join(f'{x:g},{yy:g}' for x, yy in points)
        tag, fill = ('polygon', 'white') if closed else ('polyline', 'none')
        dash = ' stroke-dasharray="12 8"' if dashed else ''
        svg.append(f'<{tag} class="outline" points="{coords}" fill="{fill}" stroke="{color}" stroke-width="3" stroke-linejoin="round" stroke-linecap="round"{dash}/>')
        if closed:
            draw.polygon(points, fill='white')
        path = points+([points[0]] if closed else [])
        if not dashed:
            draw.line(path, fill=color, width=3, joint='curve')
            return
        distance = 0
        for p, q in zip(path, path[1:]):
            length = math.dist(p, q)
            for k in range(math.ceil(length)):
                if (distance+k) % 20 < 12:
                    t, u = k/max(length, 1), min(k+1, length)/max(length, 1)
                    draw.line((p[0]+t*(q[0]-p[0]), p[1]+t*(q[1]-p[1]),
                               p[0]+u*(q[0]-p[0]), p[1]+u*(q[1]-p[1])), fill=color, width=3)
            distance += length

    def arrow(points, color, source, target, label):
        svg.append(f'<g class="edge" data-from="{source}" data-to="{target}"><title>{html.escape(label)}</title>')
        line(points, color)
        p, q = points[-2:]
        angle = math.atan2(q[1]-p[1], q[0]-p[0])
        line([(q[0]-16*math.cos(angle-.48), q[1]-16*math.sin(angle-.48)), q,
              (q[0]-16*math.cos(angle+.48), q[1]-16*math.sin(angle+.48))], color)
        svg.append('</g>')

    title = d.title.replace(': calls and data flow', '').replace(': execution order and evidence boundaries', '')
    text(center, 59, title, 34, anchor='middle')
    text(center, 99, 'Dataset → automated processing → evidence checks → validated outputs', 22, BLUE, 'middle')
    text(center, 136, 'Black: process order     Blue dashed boxes: tools, evidence and metadata', 20, BLUE, 'middle')
    routes, boxes = [], []
    for i, s in enumerate(stages):
        cy, mh = s['cy'], s['main_height']
        x, top = center-main_width/2, cy-mh/2
        nx, nt = s['note_x'], cy-s['note_height']/2
        s['layout'] = dict(x=x, y=top, width=main_width, height=mh,
                           note_x=nx, note_y=nt, note_width=call_width, note_height=s['note_height'])
        boxes.extend([(s['id'], x, top, main_width, mh),
                      (s['id']+'_note', nx, nt, call_width, s['note_height'])])
        if i:
            previous = stages[i-1]
            points = [(center, previous['cy']+previous['main_height']/2), (center, top)]
            arrow(points, INK, previous['id'], s['id'], 'Summarized process order')
            routes.append(dict(a=previous['id'], b=s['id'], points=points))
        svg.append(f'<g class="card" id="{d.key}_{s["id"]}" data-node="{s["id"]}"><title>Source nodes: {html.escape(", ".join(s["members"]))}</title>')
        shape = s['shape']
        if shape == 'cylinder':
            rx, ry = main_width/2, 14
            svg.append(f'<path class="outline" d="M {x} {top+ry} A {rx} {ry} 0 0 1 {x+main_width} {top+ry} V {top+mh-ry} A {rx} {ry} 0 0 1 {x} {top+mh-ry} Z" fill="white" stroke="{INK}" stroke-width="3"/>')
            draw.rectangle((x, top+ry, x+main_width, top+mh-ry), fill='white')
            draw.ellipse((x, top+mh-2*ry, x+main_width, top+mh), fill='white', outline=INK, width=3)
            # Cover the upper half of the bottom ellipse to leave only its rim.
            draw.rectangle((x+3, top+mh-2*ry, x+main_width-3, top+mh-ry), fill='white')
            draw.line((x, top+ry, x, top+mh-ry), fill=INK, width=3)
            draw.line((x+main_width, top+ry, x+main_width, top+mh-ry), fill=INK, width=3)
            svg.append(f'<ellipse class="outline" cx="{center}" cy="{top+ry}" rx="{rx}" ry="{ry}" fill="white" stroke="{INK}" stroke-width="3"/>')
            draw.ellipse((x, top, x+main_width, top+2*ry), fill='white', outline=INK, width=3)
        elif shape == 'diamond':
            line([(center, top), (x+main_width, cy), (center, top+mh), (x, cy)], closed=True)
        elif shape == 'output':
            line([(x+20, top), (x+main_width, top), (x+main_width-20, top+mh), (x, top+mh)], closed=True)
        else:
            line([(x, top), (x+main_width, top), (x+main_width, top+mh), (x, top+mh)], closed=True)
        for j, value in enumerate(s['main_lines']):
            text(center, cy-(len(s['main_lines'])-1)*17+j*34+9+(7 if shape == 'cylinder' else 0), value, 26, anchor='middle')
        svg.append('</g>')
        note_id = s['id']+'_note'
        svg.append(f'<g class="card" data-node="{note_id}"><title>{html.escape(s["category"])}</title>')
        radius, rounded = 24, []
        for cx, yy, start in [(nx+call_width-radius, nt+radius, -90),
                              (nx+call_width-radius, nt+s['note_height']-radius, 0),
                              (nx+radius, nt+s['note_height']-radius, 90),
                              (nx+radius, nt+radius, 180)]:
            rounded += [(cx+radius*math.cos(math.radians(a)), yy+radius*math.sin(math.radians(a))) for a in range(start, start+91, 5)]
        line(rounded, BLUE, dashed=True, closed=True)
        for j, (value, heading) in enumerate(s['note_lines']):
            text(nx+22, nt+31+j*29, value, 22, BLUE if heading else INK)
        svg.append('</g>')
        points = ([(nx+call_width, cy), (x, cy)] if s['side'] == 'left' else
                  [(nx, cy), (x+main_width-(10 if shape == 'output' else 0), cy)])
        arrow(points, BLUE, note_id, s['id'], 'Supporting information / metadata; not an execution branch')
        routes.append(dict(a=note_id, b=s['id'], points=points))
    text(center, height-29, 'Stage summaries • Detailed calls, optional paths and source links: README.md / source_audit.json', 20, BLUE, 'middle')
    svg.append('</svg>')
    raw = '\n'.join(svg)
    (out/(d.key+'.svg')).write_text(raw, encoding='utf-8')
    im.save(out/(d.key+'.png'))
    for node in d.nodes:
        node['resolved_source'] = resolve(node['source'])
        node['presentation_stage'] = next(s['id'] for s in stages if node['id'] in s['members'])
    mmd = ['---', 'config:', '  themeVariables:', '    fontSize: 22px', '---', 'flowchart TB']
    for i, s in enumerate(stages):
        label = s['title'].replace('\n', '<br/>')
        opening, closing = {'cylinder': ('[("', '")]'), 'diamond': ('{"', '"}'),
                            'output': ('[/"', '"/]'), 'process': ('["', '"]')}[s['shape']]
        mmd.append(f'  {s["id"]}{opening}{label}{closing}:::process')
        note = '<br/>'.join([s['category']]+['• '+n for n in s['notes']]).replace('"', '&quot;')
        mmd += [f'  {s["id"]}_note["{note}"]:::note', f'  {s["id"]}_note -.-> {s["id"]}']
        if i:
            mmd.append(f'  {stages[i-1]["id"]} --> {s["id"]}')
    mmd += ['  classDef process fill:#fff,stroke:#111,stroke-width:2px,color:#111',
            '  classDef note fill:#fff,stroke:#305575,stroke-width:2px,stroke-dasharray:8 5,color:#111']
    (out/(d.key+'.mmd')).write_text('\n'.join(mmd)+'\n', encoding='utf-8')
    collisions = []
    for route in routes:
        for id, x, yy, w, h in boxes:
            if id in (route['a'], route['b']):
                continue
            for p, q in zip(route['points'], route['points'][1:]):
                if p[0] == q[0] and x < p[0] < x+w and max(min(p[1], q[1]), yy) < min(max(p[1], q[1]), yy+h):
                    collisions.append((route['a'], route['b'], id))
                if p[1] == q[1] and yy < p[1] < yy+h and max(min(p[0], q[0]), x) < min(max(p[0], q[0]), x+w):
                    collisions.append((route['a'], route['b'], id))
    assert not collisions, collisions
    metadata = dict(width=width, height=height, direction='top-to-bottom', body_font=22,
                    title_font=26, nodes=len(stages), edges=len(routes), source_nodes=len(d.nodes),
                    source_edges=len(d.edges), node_edge_collisions=len(collisions), stages=stages, routes=routes)
    (out/(d.key+'.layout.json')).write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    return raw
