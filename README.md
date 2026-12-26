<img width="100%" src="https://lindali113.github.io/LindaLi113/art/rulebook.gif" alt="InTimeRS · AAAI 2027 Main Track · Adding the same rule reverses the lead, from 39 vs 25 to 46 vs 50 true positives.">

## Good Solutions Are Not Always Worth Expanding: Beyond Current-Front Selection in Pareto Rule-Set Search

[**Linge Li**](https://github.com/LindaLi113), Xuejun Cheng, Fanshuang Kong, Ningquan Weng  
<sub>[Algorithm implementation and paper writing by Linge Li](src/PROVENANCE.json)</sub>

**AAAI 2027 Main Track** · **[Interactive demo ↗](https://lindali113.github.io/LindaLi113/intimers.html)** · [Paper](paper.pdf) · [arXiv](https://arxiv.org/abs/2612.12901) · [Supplement](technical-supplement.pdf) · [Source](src/intimers) · [Code & data](code-and-data.zip)

**A rule set can lead on both precision and recall, then fall behind on both after one more rule.** InTimeRS keeps the best solutions found so far in an archive and draws candidates for expansion from a wider pool.

<details>
<summary><strong>中文简介 · AAAI-27 主会录用</strong></summary>

**当前表现最好的规则集，下一步也最值得扩展吗？**

在论文图 1 的例子里，A 原本命中 39 个正例，B 只命中 25 个，两者都误报 1 个。新规则能命中 25 个正例，其中 18 个已被 A 命中，和 B 却没有重叠。加上这条规则，A 变成 46 个，B 变成 50 个，两者都误报 2 个。**B 的精确率和召回率同时反超。**

InTimeRS 将最终保留的解与下一步允许扩展的候选分开选择。[打开演示](https://lindali113.github.io/LindaLi113/intimers.html)，点击 **Add q to both** 重现这个反例，也可以换三条规则试试。

李林格负责算法实现与论文撰写。[贡献记录](src/PROVENANCE.json)

</details>

## Why the lead changes

In the Australian training block from [Fig. 1(c–d)](paper.pdf), a case counts as positive if **any** selected rule matches it. The new rule *q* matches 25 positive cases. A already covers 18 of them. B covers none of them.

<a href="https://lindali113.github.io/LindaLi113/intimers.html"><img width="100%" src="https://lindali113.github.io/LindaLi113/art/coverage.gif" alt="Each row shows the 25 positive cases matched by q. A gains 7 and B gains 25. Each gains one false positive."></a>

| Starting rule | Before · precision / recall | After adding *q* · precision / recall |
| :--- | :--- | :--- |
| A · r₂,₃ | **97.50% / 19.90%** | 95.83% / 23.47% |
| B · r₁,₅ | 96.15% / 12.76% | **96.15% / 25.51%** |

**[Change the three rules ↗](https://lindali113.github.io/LindaLi113/intimers.html)** · [Download the standalone demo](https://github.com/LindaLi113/InTimeRS/raw/refs/heads/main/demo/intimers.html)

The demo uses aggregate counts from the paper’s 18-rule block, with 441 cases and 196 positives. It compares one shared addition (*q* = r₁,₂ by default). In the full search, the algorithm must choose parents before it sees their children.

## How InTimeRS searches

1. **Keep an archive.** Save the nondominated training solutions found so far. A solution is dominated if another is at least as good on both objectives and better on one.
2. **Choose parents.** Keep distinct candidates in the current pool eligible even when they tie or fall behind. Rank candidates using training and validation hypervolume contributions and reward coverage beyond the parents already chosen.
3. **Add one rule.** Evaluate the children of the selected parents. The optional controller uses changes in validation hypervolume to choose how many parents to expand in later rounds.

[Search loop](src/intimers/contextual_search.py) · [Parent selection](src/intimers/risk_diversity_selector.py) · [Width controller](src/intimers/contextual_controller.py)

## What the experiments show

**Reachability.** Enumerating all 262,143 nonempty subsets in the 18-rule block gives 26 distinct points on the exact Pareto front. Expanding only the current front recovers **17 of 26** (§4.1).

**Test results.** Across five methods, InTimeRS has the highest mean test hypervolume (HV) on all six datasets in [Table 2](paper.pdf). Higher HV means the precision–recall front covers more area relative to the origin.

<img width="100%" src="https://lindali113.github.io/LindaLi113/art/trials.png" alt="InTimeRS wins 24 of 30 paired trials against PORS-HVC-k10. It wins 4 on Fraud, 5 on Bank, 4 on Australian, 4 on German, 5 on MAGIC and 2 on QSAR.">

QSAR illustrates why the two summaries differ. InTimeRS wins only **2 of 5** trials there but has a higher mean. Across the six dataset means, the paired Wilcoxon comparison with PORS gives a Holm-adjusted *p* = 0.125 (§6.1).

<details>
<summary>Inspect the trial data and evaluation protocol</summary>

The figure compares InTimeRS with PORS-HVC-k10. Checks mark a higher test HV for InTimeRS and diamonds mark a higher value for PORS. Gains use the displayed means. Trial order follows `results/table2/three_method_per_trial.csv` in the [archive](code-and-data.zip).

The paper compares five methods on six datasets with five paired trials per dataset. Each split uses the same 500 candidate rules, a 50-rule limit and a ceiling of 700,000 evaluations per method. Validation HV selects the checkpoint. Test labels are reserved for final evaluation.

</details>

## Reproduce the structural audit

From the repository root, run the following commands with Python 3. This check uses only the standard library.

```bash
python3 -m zipfile -e code-and-data.zip .
cd Code_and_Data_Supplement
python3 scripts/verify_table1.py
```

<details>
<summary>Run the smoke test and the full InTimeRS experiment</summary>

Continue inside `Code_and_Data_Supplement` in a fresh Python environment. See `QUICKSTART.txt` for the package instructions.

```bash
python3 -m pip install -r environment/requirements.txt
python3 scripts/verify.py
python3 scripts/run_smoke.py
```

To run the longer 30-case InTimeRS experiment, use `python3 scripts/run_table2.py`. The archive includes the InTimeRS implementation and frozen records for the original three-method comparison. The final paper reports five methods.

</details>

## Citation and license

Use the [citation metadata](CITATION.cff) or the [arXiv record](https://arxiv.org/abs/2612.12901). The [MIT license](LICENSE) covers original software. The [paper](paper.pdf), [original submission supplement](technical-supplement.pdf) and [data](DATA_LICENSES.md) retain their respective terms. [Checksums](SHA256SUMS)
