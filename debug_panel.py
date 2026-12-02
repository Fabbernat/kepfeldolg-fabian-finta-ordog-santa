from tkinter import ttk
import tkinter as tk


class DebugPanel(ttk.Frame):
    def __init__(self, parent):
        super().__init__(parent, padding=8)
        self.trace = None
        self.summary = tk.StringVar(value='Nyiss meg egy képet a döntések megtekintéséhez.')
        ttk.Label(self, textvariable=self.summary, wraplength=1100).pack(anchor='w')
        frame = ttk.Frame(self)
        frame.pack(fill='both', expand=True)
        self.details = tk.Text(frame, height=8, wrap='word', state='disabled')
        scrollbar = ttk.Scrollbar(frame, command=self.details.yview)
        self.details.configure(yscrollcommand=scrollbar.set)
        self.details.pack(side='left',fill='both',expand=True)
        scrollbar.pack(side='right',fill='y')
        self.show(None)

    def set_trace(self, trace):
        self.trace = trace
        if trace is None:
            self.summary.set('Nincs detektálási adat.')
        else:
            records = trace['components'].values()
            accepted = sum(r['status']=='accepted' for r in records)
            rejected = sum(r['status']=='rejected' for r in records)
            marks = sum(r['status']=='mark' for r in records)
            attempts = ' | '.join(f"{a['rotation']}°, {'világos' if a['light_text'] else 'sötét'} előtér: {a['lines']} sor" for a in trace['attempts'])
            self.summary.set(f'Komponensek: {len(records)} | Elfogadva: {accepted} | Elutasítva: {rejected} | Csatolt jel: {marks}\nPróbálkozások: {attempts}')
        self.show(None)

    def show(self, ident):
        record = self.trace['components'].get(ident) if self.trace else None
        if record is None:
            text = 'Kattints egy zöld, piros vagy lila keretre a detektálási indok megjelenítéséhez.\nZöld: karakterjelölt | Narancs: szövegsor | Piros: elutasított | Lila: csatolt felső jel.\nA részletes adatok a kiválasztott (sikertelenség esetén utolsó) próbálkozáshoz tartoznak.'
        else:
            state = {'accepted':'Elfogadott karakterjelölt','rejected':'Elutasított','mark':'Csatolt felső jel'}[record['status']]
            image_label = 'Korrigált kép' if self.trace.get('deskew_angle') else 'Eredeti kép'
            text = f"#{ident} — {state}\n{record['reason']}\n{image_label} koordinátái (x1, y1, x2, y2): {record['box']}\nSzélesség: {record['width']} px | Magasság: {record['height']} px | Terület: {record['area']} px² | Kitöltöttség: {record['fill']:.1%}\n"
            if self.trace['rotation']:
                text += 'A méretfeltételek a 90°-kal elforgatott detektálási nézetben értendők.\n'
            if 'final_box' in record:
                text += f"Végső keret: {record['final_box']} | Csatolt komponensek: {record['marks']}\n"
            if 'group_height' in record:
                text += f"Csoport: {record['group']} | Medián magasság: {record['group_height']:.2f} px\n"
            if 'baseline_std' in record:
                text += f"Alsó élek szórása: {record['baseline_std']:.2f} px (maximum {record['baseline_limit']:.2f})\n"
            text += '\n'.join(f"{'✓' if ok else '✗'} {name}" for name,ok in record['checks'])
        self.details.configure(state='normal')
        self.details.delete('1.0','end')
        self.details.insert('1.0',text)
        self.details.configure(state='disabled')
