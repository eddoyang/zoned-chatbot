# Final evaluation corpus: sources

Seven AI-related PDFs for the one-time final evaluation, downloaded 29 Dec 2026.
**Do not ingest these into Zoned until the questions and expected answers are written.**
This folder sits outside `corpus/` because ingesting `corpus/` also picks up its subfolders.

| File | Document | Pages | Source |
|---|---|---|---|
| intl_ai_safety_report_2025.pdf | International AI Safety Report, January 2025 | 298 | https://arxiv.org/pdf/2501.17805 |
| intl_ai_safety_report_2026.pdf | International AI Safety Report 2026, February 2026 | 220 | https://arxiv.org/pdf/2602.21012 |
| nist_ai_rmf_1_0.pdf | NIST AI 100-1: AI Risk Management Framework 1.0 | 48 | https://nvlpubs.nist.gov/nistpubs/ai/NIST.AI.100-1.pdf |
| nist_genai_profile.pdf | NIST AI 600-1: Generative AI Profile of that framework | 64 | https://nvlpubs.nist.gov/nistpubs/ai/NIST.AI.600-1.pdf |
| who_ai_health_lmm.pdf | WHO: Ethics and governance of AI for health, guidance on large multi-modal models | 98 | https://iris.who.int/server/api/core/bitstreams/e9e62c65-6045-481e-bd04-20e206bc5039/content |
| soofi_s_pretraining_report.pdf | A Sovereign, Open-Source Foundation Model for German and English | 61 | https://arxiv.org/pdf/2607.09424 |
| one_developer_case_study.pdf | One Developer Is All You Need (two-column paper) | 10 | https://arxiv.org/pdf/2605.18461 |

Easy to confuse: the two International AI Safety Reports, and the two NIST documents.

Known quirk: the contents page (p.5) of the 2026 safety report has unreadable dot leaders. Its other pages extract without bad characters.

## SHA-256

```
668704691a2bc51c1f7630bc6a531adb33252af94a5e8475b766f59362ea9978  intl_ai_safety_report_2025.pdf
e2a35f439cafade360e4df4a2f91f217a16174bd1231f97e64f7208ffa93e225  intl_ai_safety_report_2026.pdf
7576edb531d9848825814ee88e28b1795d3a84b435b4b797d3670eafdc4a89f1  nist_ai_rmf_1_0.pdf
6e73620ab6b64e90ef2c04bf0e0d6246185a2f4b1b13cab0df494496cff89b6a  nist_genai_profile.pdf
d270d5e44c18422a65b696469584f490103363af6a248d18c0dc3692ad507812  one_developer_case_study.pdf
c63c326b3e2190c4ec4e33dbbec1acc09c242ec0a5442219ba2c3493cb20b78a  soofi_s_pretraining_report.pdf
b85c025219cc483f1e05427290660f7c6cffc7830bf2e9f5af46e4045e011d41  who_ai_health_lmm.pdf
```
