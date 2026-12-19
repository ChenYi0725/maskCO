# Data

All datasets can be downloaded from [Hugging Face](https://huggingface.co/datasets/Rick242420/MaskCO) or [Baidu Netdisk](https://pan.baidu.com/s/1eyRkLda-y6VLCgpw0Tfsyw?pwd=fd59). Below we provide instructions for converting the data into the required format.

**TSP**

Download the txt files from https://github.com/Thinklab-SJTU/Fast-T2T/tree/main/data, and run:

```
names=(
    "tsp100_concorde_7.75585"
    "tsp500_concorde_16.54581"
    "tsp1000_concorde_23.11812"
    "tsp100_uniform_1.28m_lkh5k"
    "tsp500_uniform_train_lkh5w"
)
for name in "${names[@]}"; do
    python data/tsp_convert_fmt.py \
        --src-path datasets/${name}.txt \
        --tgt-path datasets/${name}.npz
done
```

**MIS**

要執行 E1–E11 與 E7 的 MVC／MaxClique／MaxCut，請使用 [Server 完整資料準備流程](../docs/server_all_benchmarks.md)。
完整 MIS 下載後無需再抓其他資料集；流程會從官方 ER 建立 source holdout、受控 OOD 與獨立 target 資料。
預設使用重新求解的 128 節點 ER 誘導子圖，與原始 700–800 節點設定清楚區分。

可直接下載已轉好的 NPZ：[官方 MIS 檔案目錄](https://huggingface.co/datasets/Rick242420/MaskCO/tree/main/mis)。

| 分布 | 訓練圖檔 | 訓練解答檔 |
|---|---|---|
| RB 200–300 | `rb_200_300_train.npz` | `rb_200_300_train_labels.npz` |
| ER 700–800 | `er_700_800_train_repaired.npz` | `er_700_800_train_repaired_labels.npz` |

2026-12-16 確認目錄提供上述四個檔案。圖與 labels 必須成對下載；下載這些 NPZ
不必再做下方的原始格式轉換。RB 訓練圖約 526 MB、labels 約 1.76 MB；ER 圖約 12 GB，
labels 約 8.75 MB（容量以網站為準）。不要為了 MIS 另外下載整個含 TSP/CVRP 的資料庫。
參考檔案來源也可使用本頁開頭的百度備份連結。

一般 MIS 訓練以 `--data` 指定圖、`--label` 指定 labels。Benchmark 正式實驗還需
獨立 train/validation/test/confirmation split 與 manifest；下載訓練檔並不代表自動完成切分。

For the original data, follow the instructions at https://github.com/Thinklab-SJTU/Fast-T2T/tree/main/data. Then execute:

```
python -u mis_convert.py \
    --src_path mis/rb/rb200_300_test \
    --save_path mis/rb_200_300_test.npz
python -u mis_convert.py \
    --src_path mis/rb/rb200_300_train \
    --save_path mis/rb_200_300_train.npz
python -u mis_convert.py \
    --src_path mis/er/er_700_800_test \
    --save_path mis/er_700_800_test.npz
python -u mis_convert.py \
    --src_path mis/er/er_700_800_train \
    --save_path mis/er_700_800_train.npz
```

In the MIS ER training set, sample `115672` should be deleted because its `found_mis` flag is `False`. Run the following Python code:

```
import json
import numpy as np

dataset = dict(np.load('mis/er_700_800_train.npz'))

ids = dataset['ids']
edges = dataset['edges']
num_nodes = dataset['num_nodes']

delete_id = 115672
keep = ids != delete_id
ids = ids[keep]
edges = edges[keep]
num_nodes = num_nodes[keep]

np.savez_compressed('mis/er_700_800_train_repaired.npz', ids=ids, num_nodes=num_nodes, edges=edges)
```

To convert the labels, run:

```
import json
import numpy as np

num_instances = 90000

labels_list = []
for i in range(num_instances):
    with open(f'mis/rb/rb200_300_train_label/GR_200_300_{i}_unweighted.result', 'r') as f:
        lines = f.readlines()
        lines = list(map(lambda x: bool(int(x.strip())), lines))
        labels = np.array(lines, dtype='bool')
        labels_list.append(labels)

num_nodes_padded = max(list(map(lambda x: x.size, labels_list)))

labels_list = list(map(lambda x: np.pad(x, pad_width=[(0, num_nodes_padded - x.size)], mode='constant'), labels_list))
labels_array = np.stack(labels_list, axis=0)

np.savez_compressed('mis/rb_200_300_train_labels.npz', labels=labels_array)
```

and

```
import json
import numpy as np

with open('mis/er/er_700_800_train_labels/results.json', 'r') as f:
    labels = json.load(f)

new_labels = {}
for k, v in labels.items():
    new_k = int(k.split('_')[-1])
    new_labels[new_k] = v
labels = new_labels

num_instances = len(labels)

labels_array = np.zeros([num_instances, 800], dtype='bool')

for k, v in labels.items():
    if v['found_mis']:
        labels_array[k][v['mis']] = True

np.savez_compressed('mis/er_700_800_train_repaired_labels.npz', labels=labels_array)
```
