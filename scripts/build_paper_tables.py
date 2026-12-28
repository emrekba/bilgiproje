"""
Step 4a: Build the LaTeX result tables (EN + TR) of the paper from results/*.json, so that every number in the
tables is traceable to the experiment outputs. Writes paper/tables/{main_results,supplementary}{,_tr}.tex.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES, OUT = ROOT / 'results', ROOT / 'paper' / 'tables'
DS = ('veremi_ext', 'ton_iot')
K = ('precision', 'recall', 'f1', 'macro_f1', 'fpr', 'roc_auc')


def load(name):
    return json.loads((RES / name).read_text(encoding='utf-8'))


A = {(p, d): load(f'checkpoint_{p}_{d}.json')['aggregated'] for p in ('paper', 'session') for d in DS}
C = {d: load(f'm1_code_faithful_{d}.json')['aggregated'] for d in DS}
TIME = load('inference_time.json')['total_ms_per_record']
R='RoBERTa + TCN'; paper={'veremi_ext':'99.05 & 98.92 & 99.02 & N/R & 2.00 & 99.11','ton_iot':'99.18 & 99.04 & 99.12 & N/R & 2.00 & 99.25'}
def main(tr):
    names=[('M1',('M1 (yeniden)' if tr else 'M1 (repr.)'),R),('M2','M2','RoBERTa + TabLLM'),('M3','M3','TCN + TabLLM'),('M4',('M4 (önerilen)' if tr else 'M4 (prop.)'),R+' + TabLLM'),('M4_Attn','M4-Attn',('Kapılı dikkat (3 kol)' if tr else 'Gated attention (3 br.)'))]
    if tr: cap=r'Üç düzeyli karşılaştırma (sınıf dengeli \%80/\%20 ayırma; beş seed ortalaması$\pm$std, \%). (i) \cite{frimpong2025acids} içinde raporlanan değerler; (ii) bizim yeniden üretimimiz (M1); (iii) TabLLM varyantları (M2--M4). Makale ayırma birimini belirtmez; kayıt bazlı bölme bizim yorumumuzdur. Bir veri kümesindeki M1--M4-Attn satırları aynı bölmeleri ve aynı sabit UMAP--VAE--FEIF aşamasını kullanır. Kalın: M1--M4 içinde en yüksek ortalama Macro-F1. ms: RTX~3080 üzerinde toplu işlemede kayıt başına süre (metin ve pencere hazırlığı hariç). $^\dagger$\cite{frimpong2025acids} içinde RTX~4090 üzerinde VAE+FEIF süresi olarak raporlanmıştır; doğrudan karşılaştırılamaz. N/R: raporlanmamış; N/M: ölçülmedi.'
    else: cap=r'Three-level comparison (class-stratified 80/20 hold-out; mean$\pm$std over five seeds, \%). (i) values reported in~\cite{frimpong2025acids}; (ii) our reproduction (M1); (iii) TabLLM variants (M2--M4). The paper does not state the splitting unit; splitting by record is our reading. M1--M4-Attn rows of one dataset use identical splits and the same fixed UMAP--VAE--FEIF stage. Bold: highest mean Macro-F1 among M1--M4. ms: time per record in batched processing on an RTX~3080, without text and window preparation. $^\dagger$Reported in~\cite{frimpong2025acids} as VAE+FEIF time on an RTX~4090; not directly comparable. N/R: not reported; N/M: not measured.'
    o=[r'\begin{table*}[t]',r'\centering',r'\caption{'+cap+'}',r'\label{tab:results}',r'\scriptsize',r'\setlength{\tabcolsep}{4.2pt}',r'\begin{tabular}{cllccccccc}',r'\toprule',
       (r'\textbf{Veri} & \textbf{Deney} & \textbf{Kollar}' if tr else r'\textbf{Data} & \textbf{Exp.} & \textbf{Branches}')+r' & \textbf{Precision} & \textbf{Recall} & \textbf{F1} & \textbf{Macro-F1} & \textbf{FPR} & \textbf{AUC} & \textbf{ms} \\',r'\midrule']
    for i,(d,t) in enumerate(zip(DS,(r'VeReMi\_Ext','ToN-IoT'))):
        if i:o.append(r'\midrule')
        o+=[r'\multirow{6}{*}{\rotatebox{90}{\textbf{'+t+'}}}',f" & (i) {'Makale' if tr else 'Paper'} & {R} & {paper[d]} & 55$^\\dagger$ \\\\"]
        a=A['paper',d]; best=max(('M1','M2','M3','M4'),key=lambda m:a[m]['macro_f1_mean'])
        for m,n,b in names:
            c=[f"{100*a[m][k+'_mean']:.1f}$\\pm${100*a[m][k+'_std']:.1f}" for k in K]
            if m==best:c[3]=r'\textbf{'+c[3]+'}'
            o.append(f" & {n} & {b} & "+' & '.join(c)+f" & {'N/M' if m=='M4_Attn' else f'{TIME[d][m]:.2f}'} \\\\")
    return '\n'.join(o+[r'\bottomrule',r'\end{tabular}',r'\end{table*}',''])
def supp(tr):
    f=lambda a:' & '.join(f"{100*a[k+'_mean']:.1f}" for k in('f1','macro_f1','fpr')); line=lambda n,g:n+' & '+f(g[DS[0]])+' & '+f(g[DS[1]])+r' \\'
    g=lambda p,m:{d:A[p,d][m] for d in DS}
    if tr: cap=r'Ek analizler: F1 / Macro-F1 / FPR (\%, beş seed ortalaması). Üst: kayıt bazlı bölme (\emph{ad}: yalnızca eğitim verisiyle eğitilen denetimli adaptör). U1: UMAP aşaması olmadan M1. T1/T4: VAE, FEIF ve eşiğin yalnızca normal kayıtlar yerine eğitim kümesinin tamamıyla kurulduğu M1/M4. Alt: oturum-ayrık bölme (makalenin protokolü değildir).'; n=['M1-kod: eğitilmemiş TCN','U1: UMAP olmadan M1','T1: M1, eğitimin tamamı','T4: M4, eğitimin tamamı']; h=('Varyant','Kayıt bazlı bölme','Oturum-ayrık bölme (ek deney)')
    else: cap=r'Supplementary analyses: F1 / Macro-F1 / FPR (\%, mean over five seeds). Top: record-level split (\emph{ad}: train-only supervised adapter). U1: M1 without the UMAP stage. T1/T4: M1/M4 with VAE, FEIF and threshold fitted on all training records instead of normal ones only. Bottom: session-disjoint split (not the paper\'s protocol).'.replace("\\'","'"); n=['M1-code: untrained TCN','U1: M1 without UMAP','T1: M1, all training records','T4: M4, all training records']; h=('Variant','Record-level split','Session-disjoint split (supplementary)')
    o=[r'\begin{table}[t]',r'\centering',r'\caption{'+cap+'}',r'\label{tab:supp}',r'\scriptsize',r'\setlength{\tabcolsep}{1.45pt}',r'\begin{tabular}{lcccccc}',r'\toprule',r' & \multicolumn{3}{c}{\textbf{VeReMi\_Ext}} & \multicolumn{3}{c}{\textbf{ToN-IoT}} \\',r'\textbf{'+h[0]+r'} & \textbf{F1} & \textbf{M-F1} & \textbf{FPR} & \textbf{F1} & \textbf{M-F1} & \textbf{FPR} \\',r'\midrule',r'\multicolumn{7}{l}{\emph{'+h[1]+r'}} \\',
       line(n[0],C),line(n[1],g('paper','U1')),line(n[2],g('paper','T1')),line(n[3],g('paper','T4')),line(r'A1: RoBERTa$_{ad}$ + TCN',g('paper','A1')),line(r'A4: RoBERTa$_{ad}$ + TCN + TabLLM$_{ad}$',g('paper','A4')),line(r'R4: RoBERTa + TCN + TabLLM$_{raw}$',g('paper','R4')),r'\midrule',r'\multicolumn{7}{l}{\emph{'+h[2]+r'}} \\']
    o+=[line(m.replace('_','-'),g('session',m)) for m in('M1','M2','M3','M4','M4_Attn')]
    return '\n'.join(o+[r'\bottomrule',r'\end{tabular}',r'\end{table}',''])


if __name__ == '__main__':
    OUT.mkdir(parents=True, exist_ok=True)
    for name, tex in (('main_results', main(0)), ('main_results_tr', main(1)), ('supplementary', supp(0)), ('supplementary_tr', supp(1))):
        (OUT / f'{name}.tex').write_bytes(tex.encode('utf-8'))
    print(f'Wrote 4 tables to {OUT}')
