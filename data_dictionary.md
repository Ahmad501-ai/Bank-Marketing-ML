# Data dictionary — Bank Marketing (with social/economic context)

Source: UCI Bank Marketing, `bank-additional.csv`, 4,119 rows, 20 source attributes + `y`. Based on the included original documentation. Source: https://archive.ics.uci.edu/dataset/222/bank+marketing . Cite Moro, Cortez & Rita (2014), Decision Support Systems, https://doi.org/10.1016/j.dss.2014.03.001.

| Column | Type | Meaning / handling |
|---|---|---|
| age | integer | Customer age |
| job | category | Job type |
| marital | category | Marital status (divorced includes widowed) |
| education | category | Education level |
| default | category | Credit in default |
| housing | category | Housing loan |
| loan | category | Personal loan |
| contact | category | Contact channel; assumed known for planned contact |
| month | category | Last contact month in historical data; planned month at prediction |
| day_of_week | category | Last contact weekday; planned weekday at prediction |
| duration | numeric | Last call duration in seconds; excluded, unavailable before call |
| campaign | integer | Contacts during this campaign including last contact; conservatively excluded |
| pdays | integer | Days since prior campaign contact; 999 sentinel; impute after creating indicator |
| previous | integer | Contacts performed before current campaign |
| poutcome | category | Outcome of previous marketing campaign |
| emp.var.rate | numeric | Employment variation rate, quarterly |
| cons.price.idx | numeric | Consumer price index, monthly |
| cons.conf.idx | numeric | Consumer confidence index, monthly |
| euribor3m | numeric | Euribor 3-month rate, daily |
| nr.employed | numeric | Employment indicator, quarterly |
| y | binary category | Subscription outcome; no=0, yes=1; target only |

Derived feature: `previously_contacted` indicates a nonmissing `pdays` other than 999 (recorded previous-contact interval); note that some records with `pdays=999` still have earlier contacts recorded in `previous`. It is not a replacement for `previous` or `poutcome`. The categorical `unknown` marker is preserved as a category. Numeric median imputation and one-hot category learning are fitted only on training data (or the final combined train+validation refit).
