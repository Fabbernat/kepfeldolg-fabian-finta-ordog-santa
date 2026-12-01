"""Text detection and optional diagnostic data; no GUI or file handling."""
import cv2
import numpy as np


def _find_text_lines(gray, light_text, debug=False):
    source = cv2.bitwise_not(gray) if light_text else gray
    mask = cv2.adaptiveThreshold(source, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                 cv2.THRESH_BINARY_INV, 41, 9)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    x, y, width, height, area = stats.T
    tests = [
        ('Szélesség ≥ 2 px', width >= 2),
        ('Magasság ≥ 5 px', height >= 5),
        ('Terület ≥ 12 px²', area >= 12),
        ('Szélesség ≤ 2,2 × magasság', width <= 2.2 * height),
        ('Magasság ≤ 18 × szélesség', height <= 18 * width),
        ('Kitöltöttség ≥ 12%', area >= 0.12 * width * height),
        ('Magasság ≤ 30% képmagasság', height <= 0.30 * gray.shape[0]),
    ]
    valid = np.logical_and.reduce([values for _, values in tests])
    valid[0] = False
    ids = np.flatnonzero(valid)
    records = {}
    if debug:
        for i in range(1, len(stats)):
            checks = [(name, bool(values[i])) for name, values in tests]
            records[i] = {
                'id': i, 'box': (int(x[i]), int(y[i]), int(x[i]+width[i]), int(y[i]+height[i])),
                'width': int(width[i]), 'height': int(height[i]), 'area': int(area[i]),
                'fill': float(area[i]) / (int(width[i])*int(height[i])),
                'checks': checks, 'status': 'rejected', 'group': None,
                'reason': 'Nem teljesíti az előszűrés feltételeit.' if not valid[i] else 'Még nincs elfogadott szövegsor.',
                'attached_to': [], 'marks': [],
            }
    trace = {'components': records, 'mask': mask, 'joined': None,
             'character_boxes': [], 'line_boxes': [], 'light_text': bool(light_text)} if debug else None

    def reject(group, reason):
        if debug:
            for i in group:
                records[i]['reason'] = reason

    if len(ids) < 3:
        reject(ids, f'Csak {len(ids)} megfelelő komponens; legalább 3 kell.')
        return [], trace

    text_mask = valid[labels].astype(np.uint8)
    typical_height = np.median(height[ids])
    kernel = np.ones((3, max(9, int(1.9 * typical_height) | 1)), np.uint8)
    joined = cv2.dilate(text_mask, kernel)
    if debug:
        trace['joined'] = joined * 255
    _, regions, _, _ = cv2.connectedComponentsWithStats(joined, connectivity=8)
    groups = {}
    for i in ids:
        patch = labels[y[i]:y[i]+height[i], x[i]:x[i]+width[i]]
        row, col = divmod(int(np.argmax(patch == i)), int(width[i]))
        region = regions[y[i]+row, x[i]+col]
        groups.setdefault(region, []).append(i)

    lines = []
    for region, group in groups.items():
        size = np.median(height[group])
        chars = [i for i in group if 0.55 * size <= height[i] <= 1.7 * size]
        if debug:
            for i in group:
                records[i]['group'] = int(region)
                records[i]['group_height'] = float(size)
            rejected = set(group) - set(chars)
            reject(rejected, f'Magasság nem esik a csoport mediánjának 0,55–1,7-szerese közé ({size:.1f} px).')
        if len(chars) < 3:
            reject(chars, f'A csoportban csak {len(chars)} megfelelő magasságú jelölt van; legalább 3 kell.')
            continue
        bottom = y[chars] + height[chars]
        spread = np.std(bottom)
        if debug:
            for i in chars:
                records[i]['baseline_std'] = float(spread)
                records[i]['baseline_limit'] = float(0.29 * size)
        if spread > 0.29 * size:
            reject(chars, f'Az alsó élek szórása túl nagy: {spread:.2f} > {0.29*size:.2f} px.')
            continue
        left, top = min(x[chars]), min(y[chars])
        right, end = max(x[chars]+width[chars]), max(bottom)
        if right-left < 1.5*(end-top):
            reject(chars, f'A sor túl keskeny: {right-left} < {1.5*(end-top):.1f} px.')
            continue

        boxes = []
        centre = x + width / 2
        for i in chars:
            marks = np.flatnonzero(
                (area >= 3) & (height <= 0.42 * height[i])
                & (width <= max(width[i], 0.65 * height[i]))
                & (centre >= x[i]) & (centre < x[i]+width[i])
                & (y+height <= y[i]) & (y[i]-y-height <= 0.35*height[i]))
            parts = [i, *(m for m in marks if m != 0)]
            box = (int(min(x[parts])), int(min(y[parts])),
                   int(max(x[parts]+width[parts])), int(max(y[parts]+height[parts])))
            boxes.append(box)
            if debug:
                record = records[i]
                record.update(status='accepted', reason='Átment az előszűrésen és az összes szövegsor-feltételen.',
                              marks=[int(m) for m in parts[1:]], final_box=box)
                trace['character_boxes'].append((int(i), box))
                for m in parts[1:]:
                    records[m]['attached_to'].append(int(i))
        lines.append(boxes)
        if debug:
            trace['line_boxes'].append((min(b[0] for b in boxes), min(b[1] for b in boxes),
                                        max(b[2] for b in boxes), max(b[3] for b in boxes)))
    if debug:
        for record in records.values():
            if record['attached_to'] and record['status'] != 'accepted':
                record['status'] = 'mark'
                record['reason'] += ' Külön karakterként nem fogadtuk el, de felső jelként hozzákapcsoltuk: ' + ', '.join(map(str, record['attached_to']))
    return lines, trace


def find_text_lines(gray, light_text):
    return _find_text_lines(gray, light_text)[0]


def _detect(image, debug=False):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    light_text = np.median(gray) < 128
    attempts = []
    def run(trial, polarity, turns):
        lines, trace = _find_text_lines(trial, polarity, debug)
        if debug:
            attempts.append({'rotation': turns*90, 'light_text': bool(polarity), 'lines': len(lines)})
        return lines, trace

    lines, trace = run(gray, light_text, 0)
    turns = 0
    if not lines:
        for turns, trial in ((0, gray), (1, np.rot90(gray).copy())):
            polarities = (not light_text,) if turns == 0 else (light_text, not light_text)
            for polarity in polarities:
                lines, trace = run(trial, polarity, turns)
                if lines:
                    break
            if lines:
                break

    result = cv2.cvtColor(np.rot90(gray, turns).copy(), cv2.COLOR_GRAY2BGR)
    for boxes in lines:
        for x1,y1,x2,y2 in boxes:
            cv2.rectangle(result, (x1,y1), (x2-1,y2-1), (0,255,0), 1)
        left, top = min(b[0] for b in boxes), min(b[1] for b in boxes)
        right, bottom = max(b[2] for b in boxes), max(b[3] for b in boxes)
        cv2.rectangle(result, (left,top), (right-1,bottom-1), (0,165,255), 2)
    output = np.rot90(result, -turns).copy(), sum(map(len, lines)), len(lines)
    if not debug:
        return output

    def original_box(box):
        x1,y1,x2,y2 = box
        return (gray.shape[1]-y2, x1, gray.shape[1]-y1, x2) if turns else box

    for record in trace['components'].values():
        record['box'] = original_box(record['box'])
        if 'final_box' in record:
            record['final_box'] = original_box(record['final_box'])
    trace['character_boxes'] = [(i, original_box(b)) for i,b in trace['character_boxes']]
    trace['line_boxes'] = [original_box(b) for b in trace['line_boxes']]
    for name in ('mask', 'joined'):
        if trace[name] is not None:
            trace[name] = np.rot90(trace[name], -turns).copy()
    trace.update(base=gray, rotation=turns*90, attempts=attempts)
    return (*output, trace)


def detect_text(image):
    """Original three-value API, compatible with the benchmark and viewer."""
    return _detect(image)


def detect_text_debug(image):
    """Same result plus actual decisions from the selected (or last) attempt."""
    return _detect(image, debug=True)
