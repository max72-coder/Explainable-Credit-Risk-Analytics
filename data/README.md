# Dataset source
Yeh, I. (2009). Default of Credit Card Clients [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C55S3H. CC BY 4.0: https://creativecommons.org/licenses/by/4.0/.

Official dataset page: https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients

Direct official CSV: https://archive.ics.uci.edu/static/public/350/data.csv

`analysis.py` downloads the official CSV into this folder on first execution. If downloading fails, save it manually as `uci_credit_default.csv`. The original Excel file may alternatively be extracted from the UCI ZIP and passed with `--data "data/default of credit card clients.xls"`.

30,000 records, 23 original predictive fields, ID and next-month default label. Data is Taiwanese, historical (2005), and not from Bank of Baroda. Original values retained; original X1-X23/Y labels renamed for analysis. Six financial features derived. Demographic fields excluded from modelling and used for descriptive audit only.
