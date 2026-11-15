"""Genere un rendu autonome depuis les predictions finales, sans entrainement.
Usage : python build_rendu.py --pred validation/pred_final.csv --spread validation/spread_final.csv
Dependances de rendu : pandas numpy matplotlib reportlab.
"""
import argparse,base64,io,json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from matplotlib import font_manager
pdfmetrics.registerFont(TTFont("DejaVu", font_manager.findfont("DejaVu Sans")))
pdfmetrics.registerFont(TTFont("DejaVuBold", font_manager.findfont(font_manager.FontProperties(family="DejaVu Sans",weight="bold"))))
pdfmetrics.registerFontFamily("DejaVu",normal="DejaVu",bold="DejaVuBold",italic="DejaVu",boldItalic="DejaVuBold")
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import ImageReader
from reportlab.lib.pagesizes import A4
from reportlab.platypus import Paragraph
from reportlab.lib.styles import ParagraphStyle


def main():
 p=argparse.ArgumentParser();p.add_argument('--pred',default='validation/pred_final.csv');p.add_argument('--spread',default='validation/spread_final.csv');p.add_argument('--truth',default='validation/verite_horaire.csv');p.add_argument('--out',default='rendu');a=p.parse_args()
 out=Path(a.out);out.mkdir(exist_ok=True,parents=True)
 pr=pd.read_csv(a.pred).set_index('ut_ms');truth=pd.read_csv(a.truth).set_index('ut_ms');spread=pd.read_csv(a.spread).set_index('ut_ms')
 cols=list(truth);assert len(cols)==33 and pr.index.is_unique and set(cols).issubset(pr)
 assert np.isfinite(pr[cols]).all().all() and pr.index.equals(spread.index)
 assert np.isfinite(spread[cols]).all().all() and (spread[cols]>=0).all().all()
 ix=truth.index.intersection(pr.index);y=truth.loc[ix,cols];v=pr.loc[ix,cols];err=v-y
 rmse=float(np.sqrt(np.nanmean(err.to_numpy()**2)));gain=100*(1-rmse/.105753)
 e2=err**2;ss=e2.sum();table=pd.DataFrame({'rmse':np.sqrt(e2.mean()),'mae':err.abs().mean(),'biais_prediction_moins_reel':err.mean(),'part_erreur_pct':100*ss/ss.sum(),'n':err.count()}).sort_values('rmse',ascending=False)
 table.to_csv(out/'erreurs_circuits.csv',index_label='circuit')
 # Blocs de 30 jours depuis la premiere prediction, jamais moyenne de RMSE.
 ages=(ix-pr.index.min())/86400000;blocks=np.asarray(ages//30,dtype=int)
 rows=[]
 for b in np.unique(blocks):
  e=err.iloc[np.where(blocks==b)[0]].to_numpy();rows.append(dict(jour_debut=int(b*30),rmse=float(np.sqrt(np.nanmean(e**2))),biais=float(np.nanmean(e)),n=int(np.isfinite(e).sum())))
 drift=pd.DataFrame(rows);drift.to_csv(out/'erreur_par_horizon.csv',index=False)
 metrics=dict(rmse=rmse,baseline=.105753,gain_rmse_pct=gain,heures_demandees=len(pr),heures_notees=len(ix),cellules_notees=int(np.isfinite(err.to_numpy()).sum()),unite='courant, unites du kit',validation='annee2 utilisee pendant le developpement, pas un test independant',windows_verifie=False)
 (out/'metriques.json').write_text(json.dumps(metrics,indent=2,ensure_ascii=False),encoding='utf-8')
 plt.rcParams.update({'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False,'axes.labelcolor':'#334155','text.color':'#10233f','font.size':9})
 fig,ax=plt.subplots(figsize=(9,2.6));ax.plot(drift.jour_debut,drift.rmse,color='#0b8b8b',lw=2,marker='o',ms=3);ax.axhline(rmse,color='#ec8255',ls='--',label='RMSE global');ax.set(xlabel='Jours depuis le debut du reve (blocs de 30 jours)',ylabel='RMSE');ax.grid(alpha=.15);ax.legend();fig.tight_layout();fig.savefig(out/'derive.png',dpi=170);plt.close(fig)
 fig,ax=plt.subplots(figsize=(9,2.7));top=table.sort_values('part_erreur_pct',ascending=False).head(8);ax.barh(top.index[::-1],top.part_erreur_pct.iloc[::-1],color='#0b8b8b');ax.set(xlabel='Part de la somme des erreurs au carre (%)');fig.tight_layout();fig.savefig(out/'circuits.png',dpi=170);plt.close(fig)
 # Fenetres fixees a l'avance, non choisies pour leur qualite.
 panels=[];dates=pd.to_datetime(pr.index,unit='ms',utc=True)
 for circuit in ['NPWD2551','NPWD2451','NPWD2851']:
  for day in [0,180,365,600]:
   start=pr.index.min()+day*86400000;mask=(pr.index>=start)&(pr.index<start+14*86400000);t=dates[mask];pp=pr.loc[mask,circuit];yy=truth[circuit].reindex(pr.index[mask]);s=spread.loc[mask,circuit]
   fig,ax=plt.subplots(figsize=(10,3));ax.fill_between(t,np.maximum(0,pp-s),pp+s,color='#0b8b8b',alpha=.16,label='Prediction +/- dispersion (non calibree)');ax.plot(t,yy,color='#253754',lw=1,label='Reel');ax.plot(t,pp,color='#0b8b8b',lw=1,label='Reve');ax.set(ylabel='Courant (unites du kit)',title=f'{circuit} | jours {day} a {day+14}');ax.legend(fontsize=7,loc='upper right');ax.grid(alpha=.13);fig.autofmt_xdate();fig.tight_layout()
   buf=io.BytesIO();fig.savefig(buf,format='svg');plt.close(fig);svg=buf.getvalue().decode();svg=svg[svg.index('<svg'):];panels.append(f'<section class="panel" data-circuit="{circuit}" data-day="{day}">{svg}</section>')
 def img(name):return 'data:image/png;base64,'+base64.b64encode((out/name).read_bytes()).decode()
 html='''<!doctype html><html lang="fr"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Dream in Orbit — Démonstration</title><style>body{margin:0;background:#eef3f8;color:#10233f;font:16px system-ui}main{max-width:1100px;margin:auto;padding:32px}header{background:#10233f;color:white;padding:30px;border-radius:20px}h1{font-size:42px;margin:8px 0}small{letter-spacing:2px}.cards{display:flex;gap:16px;margin:24px 0}.card{background:white;padding:20px;flex:1;border-radius:14px}.big{font-size:30px;color:#087b7b;font-weight:700}.box{background:white;padding:24px;border-radius:16px;margin:20px 0}select{padding:10px;margin:8px;border:1px solid #bccbd8;border-radius:8px}svg,img{width:100%;height:auto}.panel{display:none}p{line-height:1.6}.note{border-left:4px solid #e48b57;padding-left:16px}table{border-collapse:collapse;width:100%;font-size:14px}td,th{padding:9px;border-bottom:1px solid #ddd;text-align:right}a{color:#087b7b}@media(max-width:600px){.cards{flex-direction:column}h1{font-size:30px}main{padding:12px}}</style><main><header><small>INTELLIGENCE LAB / VALIDATION DE DÉVELOPPEMENT</small><h1>Dream in Orbit</h1><p>Sept jours observés. Puis un satellite simulé, heure après heure.</p></header>'''
 html+=f'<div class="cards"><div class="card">RMSE final<div class="big">{rmse:.6f}</div></div><div class="card">Baisse vs constante<div class="big">{gain:.2f} %</div></div><div class="card">Heures simulées<div class="big">{len(pr):,}</div></div></div>'
 html+='<div class="box"><h2>Rêve contre réalité</h2><p>Choisir un circuit et une fenêtre de 14 jours. Les quatre fenêtres sont fixées à J0, J180, J365 et J600.</p><label>Circuit <select id="circuit">'+''.join(f'<option>{c}</option>' for c in ['NPWD2551','NPWD2451','NPWD2851'])+'</select></label><label>Début <select id="day">'+''.join(f'<option value="{d}">Jour {d}</option>' for d in [0,180,365,600])+'</select></label>'+''.join(panels)+'<p class="note">La bande montre le désaccord entre modèles, pas une garantie de couverture de la réalité. Les valeurs réelles absentes restent absentes.</p></div>'
 html+=f'<div class="box"><h2>Erreur au fil du rêve</h2><img alt="RMSE par blocs de 30 jours" src="{img("derive.png")}"><p>Une variation de cette courbe peut venir du régime du satellite comme de la simulation. Elle ne permet pas, seule, d’attribuer l’erreur à une dérive autorégressive.</p></div><div class="box"><h2>Où reste l’erreur ?</h2><img alt="Contributions des circuits" src="{img("circuits.png")}">{table.head(8).round(5).to_html()}</div>'
 html+='<div class="box"><h2>Ce que fait le modèle</h2><p>50 % : ensemble GRU résiduel, avec spécialistes denses pour deux circuits. 50 % : ensemble dense de contexte, corrigé grâce aux sept jours initiaux. Trois graines par ensemble, coefficients fixés.</p><p class="note">Année 2 a servi au développement. Ce score ne prédit pas le classement sur le test caché. Le bénéfice propre de la récurrence n’a pas été démontré ; la reproduction Windows reste à confirmer.</p></div><footer>Rendu du 15 novembre 2026 · Données du kit uniquement · Aucun service externe requis</footer></main><script>function show(){document.querySelectorAll(".panel").forEach(p=>p.style.display=(p.dataset.circuit===document.getElementById("circuit").value&&p.dataset.day===document.getElementById("day").value)?"block":"none")}document.querySelectorAll("select").forEach(s=>s.addEventListener("change",show));show();</script></html>'
 (out/'demo.html').write_text(html,encoding='utf-8')
 # Rapport volontairement fixe a deux pages.
 c=canvas.Canvas(str(out/'rapport_ablation.pdf'),pagesize=A4);W,HH=A4
 style=ParagraphStyle('body',fontName='DejaVu',fontSize=10,leading=14,textColor=HexColor('#253754'))
 def header(n,title):
  c.setFillColor(HexColor('#10233f'));c.rect(0,HH-104,W,104,fill=1,stroke=0);c.setFillColor(HexColor('#ffffff'));c.setFont('DejaVu',10);c.drawString(40,HH-32,'DREAM IN ORBIT / INTELLIGENCE LAB');c.setFont('DejaVuBold',21);c.drawString(40,HH-65,title);c.setFont('DejaVu',8);c.drawString(40,25,'15 novembre 2026 | Validation de developpement | Donnees du kit uniquement');c.drawRightString(W-40,25,f'{n}/2')
 def para(text,y):
  q=Paragraph(text,style);_,h=q.wrap(W-80,700);q.drawOn(c,40,y-h);return y-h-12
 header(1,'Methode et resultats');z=HH-125
 z=para('<b>Objectif.</b> Predire les 33 courants horaires depuis le planning et sept jours reels initiaux. La validation fournie couvre environ 680 jours de prediction, au-dela de l\'horizon d\'un an annonce. Aucune consommation future n\'entre dans la prediction.',z)
 z=para('<b>Protocole.</b> Apprentissage sur annee1 ; comparaisons chronologiques internes 60-80 % et 80-100 %, puis controle sur annee2. Cette derniere a ete consultee plusieurs fois : elle est une validation de developpement, pas un test independant. Normalisation apprise sur le bloc d\'entrainement.',z)
 z=para('<b>Modele retenu.</b> Melange fixe 50/50 : (1) trois GRU residuels, initialises sur sept jours, qui reutilisent leurs predictions, avec specialistes denses NPWD2451/NPWD2851 ; (2) trois MLP de contexte (128/128, SiLU), corriges par le biais mesure sur les seuls sept jours initiaux. Les specialistes et la branche contexte utilisent le planning ; la prediction combinee n\'est pas reinjectee dans les GRU.',z)
 z=para('<b>Variables.</b> Fractions horaires des modes FTL, communications et couverture ; indicateurs solaires issus des angles et de LT ; commandes DMOP et temps depuis les commandes ; evenements d\'ombre EVTF et historiques causaux. Les flux sont des indicateurs physiques approches, pas un bilan thermique exact.',z)
 results=[('Constante initiale','0,105753'),('Ridge FTL','0,104479'),('GRU residuel, trois graines','0,104287'),('GRU + specialistes denses (Windows)','0,099301'),('Melange 50/50, contexte une graine','0,092041'),('Melange 50/50, contexte trois graines','0,091308'),('Livraison reentrainee et verifiee',f'{rmse:.6f}')]
 for name,val in results:
  c.setFillColor(HexColor('#eef3f8'));c.rect(40,z-22,W-80,22,fill=1,stroke=0);c.setFillColor(HexColor('#10233f'));c.setFont('DejaVu',9);c.drawString(48,z-15,name);c.drawRightString(W-48,z-15,val);z-=25
 z-=10;z=para(f'<b>Resultat.</b> {len(ix):,} heures notees, {metrics["cellules_notees"]:,} cellules. RMSE {rmse:.6f} : baisse de {gain:.2f} % face a la constante. L\'objectif de -20 % (0,084602) n\'est pas atteint. Le passage 0,091308 a 0,091278 vient du reentrainement, sans nouvelle architecture ; l\'origine exacte de l\'ecart numerique historique reste non isolee.',z)
 c.showPage();header(2,'Ablations, limites et verification');z=HH-125
 z=para('<b>Memoire.</b> Comparaison historique : ensemble MLP 0,104263 contre GRU residuel 0,104287. Aucun gain propre de la recurrence n\'est demontre. L\'amelioration finale ne doit pas lui etre attribuee seule.',z)
 z=para('<b>Contexte et stabilite.</b> Pour NPWD2551, LT ameliore le boosting sur les deux blocs internes (+21,08 % et +27,71 %), mais les gains dependent du circuit. L\'essai neuronal thermique varie fortement selon la graine. Ajouter des entrees ou des couches ne garantit pas une meilleure generalisation.',z)
 z=para('<b>Derniers essais rejetes.</b> Calibration par mode : petits gains internes, mais RMSE externe 0,091304 contre 0,091278. Moyenne des poids des epoques 21-30 : ensembles internes 0,095430 vers 0,096658 et 0,062580 vers 0,062900 ; rejet avant evaluation externe. Ces comparaisons sont des diagnostics de developpement, sans garantie statistique.',z)
 c.drawImage(str(out/'derive.png'),40,z-155,width=W-80,height=149);z-=170
 worst=table.sort_values('part_erreur_pct',ascending=False).head(3)
 z=para('<b>Erreurs finales.</b> Principaux contributeurs : '+', '.join(f'{k} ({r.part_erreur_pct:.1f} %)' for k,r in worst.iterrows())+'. La courbe ci-dessus donne la RMSE par blocs de 30 jours ; ses variations confondent les changements de regime et une eventuelle derive de simulation.',z)
 z=para('<b>Incertitude.</b> Dispersion des combinaisons de membres, non calibree : aucune promesse de couverture a 68 % ou 95 %. Les membres partagent les donnees et ne sont pas independants.',z)
 z=para('<b>Reproductibilite.</b> Interface predict.py et train.py en une commande ; 15 checkpoints. Onze tests techniques historiques passent. Deux reentrainements complets ont donne des parametres identiques dans l\'environnement Linux documente. Verification Windows encore attendue. Les poids de livraison sont preserves.',z)
 z=para('<b>Sources et preuves.</b> experiments/README.md et delivery_checks.json ; erreurs_circuits.csv et erreur_par_horizon.csv. Inspiration dense : github.com/shelfwise/Mars-Express-Challenge. Les scores de cet ancien concours ne sont pas comparables a notre protocole.',z)
 if z<40:raise ValueError(f'Rapport trop long : {z}')
 c.save();print(json.dumps(metrics,ensure_ascii=False));print(table.head(5).to_string())

if __name__=='__main__':main()
