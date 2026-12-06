import json

from PIL import ImageDraw


BOX_COLORS = {'character': '#00ff00', 'line': '#ffa500'}


class AnnotationSession:
    def __init__(self, trace):
        boxes = [('line', box) for box in trace['line_boxes']]
        boxes.extend(('character', box) for _, box in trace['character_boxes'])
        self.boxes = dict(enumerate(boxes))
        self.component_ids = {index: ident for index, (ident, _) in
                              enumerate(trace['character_boxes'], start=len(trace['line_boxes']))}
        self.history = []
        self.redo_history = []
        self.next_id = len(boxes)

    def add(self, kind, box):
        ident = self.next_id
        self.next_id += 1
        entry = (kind, box)
        self.boxes[ident] = entry
        self.history.append((ident, entry, True))
        self.redo_history.clear()
        return ident

    def remove(self, ident):
        self.history.append((ident, self.boxes.pop(ident), False))
        self.redo_history.clear()

    def undo(self):
        change = self.history.pop()
        self.redo_history.append(change)
        ident, entry, added = change
        if added:
            del self.boxes[ident]
        else:
            self.boxes[ident] = entry

    def redo(self):
        change = self.redo_history.pop()
        self.history.append(change)
        ident, entry, added = change
        if added:
            self.boxes[ident] = entry
        else:
            del self.boxes[ident]

    def save(self, folder, source_name, picture, quarter_turns, deskew_angle):
        output = picture.copy()
        draw = ImageDraw.Draw(output)
        coordinates = {'character': [], 'line': []}
        for kind in ('line', 'character'):
            for box_kind, box in self.boxes.values():
                if box_kind == kind:
                    x1, y1, x2, y2 = box
                    draw.rectangle((x1, y1, x2 - 1, y2 - 1), outline=BOX_COLORS[kind],
                                   width=2 if kind == 'line' else 1)
                    coordinates[kind].append(box)
        data = {
            'source_image': source_name,
            'image_size': list(picture.size),
            'bbox_format': 'xyxy_half_open',
            'quarter_turns_clockwise': quarter_turns,
            'deskew_degrees_counterclockwise': deskew_angle,
            'character_boxes': coordinates['character'],
            'line_boxes': coordinates['line'],
        }
        folder.mkdir(parents=True, exist_ok=True)
        version = 1
        while True:
            suffix = '' if version == 1 else f'_{version}'
            stem = f'{source_name}_cimkezett{suffix}'
            png = folder / f'{stem}.png'
            labels = folder / f'{stem}.json'
            created = []
            try:
                with png.open('xb') as image_file:
                    created.append(png)
                    with labels.open('x', encoding='utf-8') as label_file:
                        created.append(labels)
                        output.save(image_file, format='PNG')
                        json.dump(data, label_file, ensure_ascii=False, indent=2)
                return png
            except FileExistsError:
                for path in created:
                    path.unlink()
                version += 1
            except Exception:
                for path in created:
                    path.unlink()
                raise
