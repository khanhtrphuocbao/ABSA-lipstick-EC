# Aspect-based sentiment analysis of Vietnamese lipstick reviews

Detects what a Shopee review talks about and how the buyer feels about it. For example, "Màu son đẹp nhưng giao hàng chậm" gives `COLOUR: Positive` and `SHIPPING: Negative`.

The project compares TF-IDF + logistic regression, BiGRU and PhoBERT under one locked evaluation protocol, with two configurations and three seeds per family.

- **Data:** 12,981 training, 1,623 validation and 1,623 test reviews; seven core aspects with three polarities, plus `OTHERS`.
- **Protocol:** labels, metrics and experiment settings are locked in `protocols/`, with separate test subsets for reviews that do not overlap with training.

**[Open the project folder and full documentation](Aspect-based-Sentiment-Analysis-for-Vietnamese-Reviews-about-Beauty-Product-on-E-commerce-Websites/README.md)** (Vietnamese)

| Folder | Content |
| --- | --- |
| [`src/`](Aspect-based-Sentiment-Analysis-for-Vietnamese-Reviews-about-Beauty-Product-on-E-commerce-Websites/src) | training, evaluation and error analysis |
| [`protocols/`](Aspect-based-Sentiment-Analysis-for-Vietnamese-Reviews-about-Beauty-Product-on-E-commerce-Websites/protocols) | locked data and evaluation rules |
| [`reports/`](Aspect-based-Sentiment-Analysis-for-Vietnamese-Reviews-about-Beauty-Product-on-E-commerce-Websites/reports) | exploratory analysis and experiment notes |
| [`tests/`](Aspect-based-Sentiment-Analysis-for-Vietnamese-Reviews-about-Beauty-Product-on-E-commerce-Websites/tests) | unit and regression tests |

Final test scores are not committed yet, so this page does not quote any.

## Credit

The dataset and the original BiLSTM, BiGRU and Conv1D notebooks come from [Tran, Le and Do, PACLIC 2022](https://aclanthology.org/2022.paclic-1.84/). The protocol and the current three-model pipeline were added in this repository.
