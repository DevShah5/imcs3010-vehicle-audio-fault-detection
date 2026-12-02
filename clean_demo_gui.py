"""Simple GUI for existing saved classifier; no retraining or fabricated confidence.
Run from any working directory: python path/to/clean_demo_gui.py
"""
from pathlib import Path
import json, tkinter as tk
from tkinter import ttk, filedialog, messagebox
from final_vehicle_demo import predict_one

HERE=Path(__file__).resolve().parent
NAVY='#101D30'; PANEL='#192A40'; LIGHT='#F3F7FC'; MUTED='#A4B5C8'; ACCENT='#71E6B5'; WARNING='#FFD08B'

class Demo:
    def __init__(self, root):
        self.root=root; root.title('Vehicle Sound Analyzer | Final Project'); root.geometry('760x635');root.minsize(680,580);root.configure(bg=NAVY)
        self.state=tk.StringVar(value='idle');self.file=None;self.last=None
        self.caption=tk.StringVar(value='No recording selected')
        self.status=tk.StringVar(value='Choose a WAV file to begin')
        self.detail=''
        self.build()

    def text(self,parent,s,size=11,fg=LIGHT,bold=False,bg=NAVY,**kw):
        return tk.Label(parent,text=s,fg=fg,bg=bg,font=('Segoe UI',size,'bold' if bold else 'normal'),**kw)

    def build(self):
        outer=tk.Frame(self.root,bg=NAVY,padx=36,pady=20);outer.pack(fill='both',expand=True)
        self.text(outer,'VEHICLE SOUND ANALYZER',size=21,bold=True).pack(anchor='w')
        self.text(outer,'Upload a recording. Get one clear prediction.',size=11,fg=MUTED).pack(anchor='w',pady=(4,20))
        card=tk.Frame(outer,bg=PANEL,padx=22,pady=18);card.pack(fill='x')
        self.text(card,'1  SELECT SOUND TYPE',size=10,bold=True,fg=MUTED,bg=PANEL).pack(anchor='w')
        opts=tk.Frame(card,bg=PANEL);opts.pack(fill='x',pady=(10,15))
        for val,title in [('idle','Engine idle'),('startup','Startup'),('brakes','Braking')]:
            tk.Radiobutton(opts,text=title,variable=self.state,value=val,bg=PANEL,fg=LIGHT,selectcolor=NAVY,activebackground=PANEL,activeforeground=LIGHT,font=('Segoe UI',11),indicatoron=True,padx=3,command=self.clear_result).pack(side='left',padx=(0,23))
        self.text(card,'2  CHOOSE A RECORDING',size=10,bold=True,fg=MUTED,bg=PANEL).pack(anchor='w')
        ctl=tk.Frame(card,bg=PANEL);ctl.pack(fill='x',pady=(10,8))
        tk.Button(ctl,text='Browse WAV',command=self.browse,bg=ACCENT,fg=NAVY,activebackground='#B3F6D5',font=('Segoe UI',11,'bold'),relief='flat',padx=19,pady=9,cursor='hand2').pack(side='left')
        tk.Button(ctl,text='Sample clips',command=self.samples,bg='#29405B',fg=LIGHT,activebackground='#38536E',font=('Segoe UI',10),relief='flat',padx=13,pady=10,cursor='hand2').pack(side='left',padx=9)
        self.text(card,'Samples include original and genuinely held-out KweriMoto clips.',size=9,fg=MUTED,bg=PANEL).pack(anchor='w')
        self.text(card,'',size=9,bg=PANEL).pack()
        self.label_file=self.text(card,'No file selected',size=10,fg=LIGHT,bg=PANEL,anchor='w',wraplength=600,justify='left');self.label_file.pack(anchor='w',fill='x',pady=(0,12))
        self.runbtn=tk.Button(card,text='ANALYZE RECORDING',command=self.analyze,bg=ACCENT,fg=NAVY,font=('Segoe UI',11,'bold'),relief='flat',pady=11,cursor='hand2');self.runbtn.pack(fill='x')
        result=tk.Frame(outer,bg=PANEL,padx=22,pady=18);result.pack(fill='both',expand=True,pady=(16,0))
        self.text(result,'RESULT',size=10,bold=True,fg=MUTED,bg=PANEL).pack(anchor='w')
        self.big=self.text(result,'Ready to analyze',size=23,bold=True,bg=PANEL,fg=LIGHT);self.big.pack(anchor='w',pady=(10,5))
        self.explain=self.text(result,'The prediction will appear here.',size=11,fg=MUTED,bg=PANEL,justify='left',anchor='w',wraplength=625);self.explain.pack(anchor='w',fill='x')
        more=tk.Frame(result,bg=PANEL);more.pack(fill='x',pady=(20,0),side='bottom')
        tk.Button(more,text='Prediction details',command=self.show_details,bg='#29405B',fg=LIGHT,relief='flat',padx=12,pady=8).pack(side='left')
        tk.Button(more,text='Test evidence',command=self.show_evidence,bg='#29405B',fg=LIGHT,relief='flat',padx=12,pady=8).pack(side='left',padx=10)
        self.text(outer,'Research demonstration — not a mechanical diagnosis. External reliability remains limited.',size=9,fg=WARNING).pack(anchor='w',pady=(15,0))

    def clear_result(self):
        self.big.config(text='Ready to analyze',fg=LIGHT);self.explain.config(text='Choose a compatible WAV recording.');self.last=None

    def set_file(self,p):
        self.file=Path(p);self.label_file.config(text=self.file.name);self.clear_result()

    def browse(self):
        p=filedialog.askopenfilename(initialdir=str(HERE),filetypes=[('WAV audio','*.wav')],title='Choose a vehicle audio recording')
        if p:self.set_file(p)

    def samples(self):
        win=tk.Toplevel(self.root);win.title('Choose a sample recording');win.geometry('640x420');win.configure(bg=NAVY)
        self.text(win,'Sample WAV recordings',size=17,bold=True).pack(anchor='w',padx=22,pady=(18,5))
        self.text(win,'Original test clips have known labels. External clips show both successes and mistakes.',size=10,fg=MUTED,wraplength=580,justify='left').pack(anchor='w',padx=22,pady=(0,15))
        samples=[]
        for p in sorted((HERE/'demo_examples').glob(f'{self.state.get()}*.wav')):
            samples.append((p,'Original dataset | labelled '+('normal' if 'normal' in p.name else 'faulty')))
        if self.state.get()=='idle':
            # External labels are supplied by KweriMoto, not mechanically verified.
            for cls in ['normal','faulty']:
                for p in sorted((HERE/'external_holdout'/cls).glob('*.wav'))[:6]:
                    samples.append((p,'HELD-OUT KweriMoto | source-labelled '+cls))
        frame=tk.Frame(win,bg=NAVY);frame.pack(fill='both',expand=True,padx=20,pady=(0,15))
        canvas=tk.Canvas(frame,bg=NAVY,highlightthickness=0);bar=ttk.Scrollbar(frame,orient='vertical',command=canvas.yview);items=tk.Frame(canvas,bg=NAVY)
        items.bind('<Configure>',lambda e:canvas.configure(scrollregion=canvas.bbox('all')))
        canvas.create_window((0,0),window=items,anchor='nw');canvas.configure(yscrollcommand=bar.set);canvas.pack(side='left',fill='both',expand=True);bar.pack(side='right',fill='y')
        for p,desc in samples:
            row=tk.Frame(items,bg=PANEL,padx=12,pady=8);row.pack(fill='x',pady=4)
            def pick(path=p):self.set_file(path);win.destroy()
            tk.Button(row,text='Use',command=pick,bg=ACCENT,fg=NAVY,relief='flat',padx=10).pack(side='right')
            self.text(row,p.name,size=9,bold=True,bg=PANEL,anchor='w').pack(anchor='w')
            self.text(row,desc,size=9,fg=MUTED,bg=PANEL).pack(anchor='w')
        if not samples:self.text(items,'No samples available for this category.',fg=MUTED).pack()

    def analyze(self):
        if not self.file:messagebox.showinfo('Choose audio','Please choose a WAV recording first.');return
        try:
            result=predict_one(HERE/'final_models',self.state.get(),self.file)
            self.last=result
            source='KweriMoto external source' if 'external_holdout' in str(self.file) else ('Original dataset held-out sample' if 'demo_examples' in str(self.file) else 'User-selected WAV recording')
            if result['result'].startswith('UNFAMILIAR'):
                self.big.config(text='UNFAMILIAR RECORDING',fg=WARNING)
                self.explain.config(text=f'{source}\nThe audio differs from the training examples. The underlying score is available in Prediction details, but this is not a dependable fault diagnosis.')
            elif result['result']=='FAULT-LIKE':
                self.big.config(text='FAULT-LIKE SOUND',fg='#FFB4A2')
                self.explain.config(text=f'{source}\nThe classifier found patterns resembling its labelled faulty training examples. This is not proof of a mechanical fault.')
            else:
                self.big.config(text='NORMAL-LIKE SOUND',fg=ACCENT)
                self.explain.config(text=f'{source}\nThe sound is more consistent with labelled normal training examples. This is not a guarantee that the car is healthy.')
        except Exception as e:messagebox.showerror('Cannot analyze recording',str(e))

    def show_details(self):
        if not self.last:messagebox.showinfo('No prediction','Analyze a recording first.');return
        r=self.last
        msg=(f"Sound type: {r['state']}\nModel: {r['model']}\nScore: {r['fault_like_score']:.4f} (not a calibrated fault probability)\nDecision threshold: {r['decision_threshold']:.4f}\nFeature distance: {r['feature_distance']:.3f}\nUnfamiliar-audio cutoff: {r['unfamiliar_threshold']:.3f}\nDuration: {r['duration_sec']} seconds\n\nA score above the threshold is classified fault-like, unless the unfamiliar-audio warning is shown.\n\nScores are specific to the trained model and should not be interpreted as vehicle health probabilities.")
        messagebox.showinfo('Prediction details',msg)

    def show_evidence(self):
        e=json.loads((HERE/'metrics.json').read_text())
        df=__import__('pandas').read_csv(HERE/'final_models'/'holdout_summary.csv')
        by={r.state:r for _,r in df.iterrows()}
        msg=(f"EXTERNAL KWERIMOTO HELD-OUT CLIPS\n"
             f"Model: adapted idle classifier\n"
             f"Test recordings: {e['n_test']} ({e['n_normal']} labelled normal, {e['n_faulty']} labelled faulty)\n"
             f"Accuracy: {e['accuracy']:.1%} | ROC-AUC: {e['roc_auc']:.3f}\n"
             f"Correct normal: {e['tn']}/{e['n_normal']} | Correct faults: {e['tp']}/{e['n_faulty']}\n"
             f"False alarms: {e['fp']} | Missed faults: {e['fn']}\n\n"
             f"ORIGINAL DATASET (SEPARATE CLIP HOLDOUT)\n"
             f"Startup: {by['startup'].accuracy:.1%} accuracy, n={int(by['startup'].n)}\n"
             f"Brakes: {by['brakes'].accuracy:.1%} accuracy, n={int(by['brakes'].n)}\n\n"
             "IMPORTANT: KweriMoto contains source confounding: normal clips originate from Revix, faults from AudioSet.\n"
             "The idle model was ADAPTED using additional KweriMoto development clips; this is a held-out clip test, NOT a wholly unseen-source result.\n"
             "An unfamiliar-audio warning can override a displayed normal/fault label; the metrics use the raw threshold predictions.\n"
             "The classifier is a research prototype, not a confirmed mechanical diagnosis.")
        messagebox.showinfo('Evaluation evidence',msg)

if __name__=='__main__':
    root=tk.Tk();Demo(root);root.mainloop()
