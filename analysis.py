"""Run from the repository root with Python 3.12."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

out = Path("results")
out.mkdir(exist_ok=True)
data = pd.read_csv("digits.csv", dtype=str).apply(pd.to_numeric, errors="raise")
cols = [f"pixel_{r}_{c}" for r in range(8) for c in range(8)]
X = data[cols]
y = data.digit
assert data.shape == (1797, 65) and not data.isna().any().any()
assert (data % 1 == 0).all().all() and X.min().min() >= 0 and X.max().max() <= 16
assert set(y) == set(range(10)) and not X.duplicated().any()
train, test = train_test_split(data.index, test_size=.2, stratify=y, random_state=42)
# Match image summaries to labels by row ID. Keep these features out of the SVM.
images = X.to_numpy().reshape(-1,8,8)
features = pd.DataFrame(dict(ink=images.sum((1,2)),active=(images>0).sum((1,2)),
                             center=images[:,3:5,3:5].sum((1,2))))
a = features.join(y, validate="one_to_one").loc[train]
a.to_csv(out/"training.csv")
a.groupby("digit").agg({"ink":["count","mean","std"],"center":["mean","std"]}).to_csv(out/"summary.csv")
# Test a geometric hypothesis about the center of a loop versus a crossing.
zero, eight = [a.loc[a.digit==k,"center"] for k in (0,8)]
w = stats.ttest_ind(eight,zero,equal_var=False)
reg = stats.linregress(a.active,a.ink)
ci = stats.t.interval(.95,len(a)-2,loc=reg.slope,scale=reg.stderr)
# Standardization is learned anew in each training fold.
model = make_pipeline(StandardScaler(), SVC(kernel="rbf"))
cv = StratifiedKFold(5,shuffle=True,random_state=42)
grid = GridSearchCV(model,{"svc__C":[1,10,100],"svc__gamma":[.001,.01,.1]},
                    scoring="f1_macro",cv=cv)
grid.fit(X.loc[train],y.loc[train])
scores = pd.DataFrame(grid.cv_results_)[["param_svc__C","param_svc__gamma","mean_test_score","std_test_score"]]
scores.to_csv(out/"cv.csv",index=False)
pred = grid.predict(X.loc[test])
actual = y.loc[test]
errors = test[pred!=actual]
pd.DataFrame({"actual":actual,"prediction":pred}).to_csv(out/"predictions.csv")
cm = confusion_matrix(actual,pred)
np.savetxt(out/"confusion.csv",cm,fmt="%d",delimiter=",")
with open(out/"analysis.txt","w") as f:
    for item in [y.value_counts().sort_index(),a.describe(),a.groupby("digit").center.agg(["size","mean","std"]),
                 w,w.confidence_interval(),reg,ci,reg.rvalue**2,scores,grid.best_params_,
                 (actual==a.digit.mode()[0]).mean(),classification_report(actual,pred,digits=4),cm,errors]:
        print(item,file=f)

navy,teal = "#152d49","#007f78"
plt.rcParams.update({"font.size":13,"axes.spines.top":False,"axes.spines.right":False,
                     "axes.labelcolor":navy,"text.color":navy})
def finish(name):
    plt.tight_layout()
    plt.savefig(out/(name+".png"),dpi=150)
    plt.close()

for name,ids in [("examples",[a[a.digit==d].index[0] for d in range(10)]),("errors",errors)]:
    fig,axs = plt.subplots(2, int(np.ceil(len(ids)/2)),figsize=(8,4),squeeze=False)
    for ax in axs.flat:
        ax.axis("off")
    for ax,i in zip(axs.flat,ids):
        ax.imshow(images[i],cmap="Blues",vmin=0,vmax=16,interpolation="nearest")
        if name=="errors":
            ax.set_title(f"{y[i]} read as {pred[test.get_loc(i)]}",fontsize=11)
    finish(name)
fig,ax=plt.subplots(figsize=(8,4))
ax.hist(a.ink,bins=18,color=teal,edgecolor="white")
ax.set(xlabel="Total ink (on pixels)",ylabel="Training images")
finish("ink")
fig,ax=plt.subplots(figsize=(8,4))
ax.boxplot([a[a.digit==k].center for k in range(10)],tick_labels=range(10),patch_artist=True,
           boxprops=dict(facecolor="#aae1db"),medianprops=dict(color=navy,linewidth=2))
ax.set(xlabel="Digit",ylabel="Ink in four central cells")
finish("center")
fig,ax=plt.subplots(figsize=(8,4))
ax.scatter(a.active,a.ink,c=teal,s=14,alpha=.19)
xx=np.array([a.active.min(),a.active.max()])
ax.plot(xx,reg.intercept+reg.slope*xx,color="#bc482a",lw=3)
ax.set(xlabel="Nonempty cells",ylabel="Total ink (on pixels)")
finish("fit")
