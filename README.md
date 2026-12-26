<a href="https://lindali113.github.io/LindaLi113/intimers.html"><img width="100%" src="https://lindali113.github.io/LindaLi113/art/lantern.gif" alt="InTimeRS. A market and a ferry at dusk. Open the Lantern Inn demo."></a>

## Good Solutions Are Not Always Worth Expanding: Beyond Current-Front Selection in Pareto Rule-Set Search

[**Linge Li**](https://github.com/LindaLi113), Xuejun Cheng, Fanshuang Kong, Ningquan Weng

**AAAI 2027 Main Track**　·　[Paper](paper.pdf)　·　[arXiv](https://arxiv.org/abs/2612.12901)　·　[Cite](CITATION.cff)　·　[Play the demo ↗](https://lindali113.github.io/LindaLi113/intimers.html)

*You can put a supper notice at the market or by the ferry. The innkeeper will put up one more at the town gate. Where would you put yours?*

**[Try the Lantern Inn ↗](https://lindali113.github.io/LindaLi113/intimers.html)**  
Choose a route, then see whom the gate sign reaches for the first time. The travelers and counts are fictional.

### Which rule sets deserve another step?

When two rules cover the same case, it only counts once. A rule that adds very little to one set may bring in many new cases for another. This makes it risky to discard a candidate simply because it trails on both precision and recall today.

InTimeRS separates two decisions. Which solutions should we keep? Which ones should we expand next? The first determines the archive. The second can draw on a wider pool.

<details>
<summary>中文简介</summary>

酒馆要招揽客人。你可以去市集或渡口贴一张告示，店主还会在城门口再贴一张。你会先去哪儿？

两张告示可能被同一批人看到。第一张招来的客人多，等第二张贴出去，两处合起来能招来的客人还会更多吗？[去酒馆试一次](https://lindali113.github.io/LindaLi113/intimers.html)。人物和数字都是为演示设计的。

规则集搜索也有类似的问题。InTimeRS 把“当前哪些解值得保留”和“下一步从哪些解继续扩展”分开处理。论文中的方法与实验见[正文](paper.pdf)。

</details>

### Project materials

This branch contains the paper and a [standalone teaching demo](demo/intimers.html). It does not include the experimental implementation, data bundles or run logs. For questions about research materials, [open an issue](https://github.com/LindaLi113/InTimeRS/issues).

[Algorithm implementation and paper writing by Linge Li](PROVENANCE.md) · [Software license](LICENSE) · [Data attribution](DATA_LICENSES.md) · [Paper checksum](SHA256SUMS)
