"""Fine-tune the phase-attention network on two sections of the same recording."""
import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL","2")
os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score
from .refine import training_pairs, select_pairs
from .train import weights


def paired_training(data,dest):
    import tensorflow as tf
    seed=415
    tf.keras.utils.set_random_seed(seed)
    rng=np.random.default_rng(seed)
    ids,split,y,sites,phase=(data[k] for k in ("ids","splits","y","sites","phase"))
    rec,table,counts=training_pairs(ids,phase,split=="train")
    w=weights(sites[rec],y[rec])
    val=split=="val"
    with np.load("models/acoustic.npz") as scaler:
        x=np.clip((data["windows"][:,:,:13]-scaler["mean"][:13])/scaler["std"][:13],-5,5)
    vx=x[val[ids]]
    vid=ids[val[ids]]
    num=np.bincount(vid,minlength=len(y))[val]
    k=tf.keras
    network=k.models.load_model(dest/"specialist.keras",compile=False)
    for layer in network.layers[:5]:
        layer.trainable=False
    view=k.Model(network.input, [network.output,network.get_layer("phase").output])
    a,b=[k.Input((250,13)) for _ in range(2)]
    sa,pa=view(a)
    sb,pb=view(b)
    label=k.layers.Average()([sa,sb])
    diff=k.layers.Subtract()([sa,sb])
    model=k.Model([a,b],[label,diff,pa,pb])
    ce="sparse_categorical_crossentropy"
    model.compile(optimizer=k.optimizers.Adam(0.00045,clipnorm=1.0),
      loss=[k.losses.BinaryCrossentropy(label_smoothing=.025),"mse",ce,ce],
      loss_weights=[1,.35,.25,.25])
    best=-1
    for epoch in range(12):
        first,second=np.split(select_pairs(table,counts,rng),2)
        ta,tb=phase[first,1::2],phase[second,1::2]
        aug=x[second]*rng.uniform(.7,1.3,(len(second),1,13))
        model.fit([x[first],aug],[y[rec],np.zeros((len(rec),1)),np.maximum(0,ta-1),np.maximum(0,tb-1)],
                  sample_weight=[w,w,(ta>0).astype("float32"),(tb>0).astype("float32")],epochs=1,batch_size=96,verbose=0)
        p=network.predict(vx,batch_size=128,verbose=0).ravel()
        pred=np.bincount(vid,weights=p,minlength=len(y))[val]/num
        auc=float(roc_auc_score(y[val],pred))
        print("paired",epoch+1,round(auc,4),flush=True)
        if auc>best:
            best=auc
            network.save(dest/"paired.keras")
            (dest/"paired.json").write_text(json.dumps({"seed":seed,"epoch":epoch+1,
                 "validation_auc":auc,"records":len(rec),"windows":int(counts.sum())}))
            np.save(dest/"paired-val.npy",p.reshape(-1,2))


if __name__=="__main__":
    import tensorflow as tf
    tf.config.threading.set_intra_op_parallelism_threads(5)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    with np.load("data/phase-dev.npz") as saved:
        paired_training(dict(saved),Path("data/refined"))
