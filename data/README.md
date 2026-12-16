# Data acquisition and attribution

**Source:** Cortez, P. (2008). *Student Performance* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5TG7T

- Dataset page: https://archive.ics.uci.edu/dataset/320/student-performance
- Original archive: https://archive.ics.uci.edu/static/public/320/student+performance.zip
- UCI lists the dataset under CC BY 4.0: https://creativecommons.org/licenses/by/4.0/
- Use only `student-por.csv` with semicolon-separated fields, in its original row order (649 × 33). Do not merge the mathematics course data or reorder the rows before splitting.
- Target: `low_performance = 1` when `G3 < 10`; otherwise 0.
- The public data are educational records from two Portuguese schools, not a local or clinical sample. No patient records were used or are provided.

For an independent experiment, either download the original file to `data/student-por.csv` or let the reproduction command download the UCI ZIP. The target and engineered features are added in code. The data dictionary and methodological details are in the [final report](../reports/Final_Capstone_Report.pdf).

No original row-level data or archived per-record predictions are distributed in this repository candidate. Obtain the public dataset directly from UCI for new research runs. Do not upload any patient, school-identifiable or private data to this repository.
