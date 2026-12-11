Electric Vehicle Survey 2025: novated leasing, home batteries and electric vehicle choice

Usman Yousaf and Madeha Aslam

analysis.py produces the results reported in two journal articles on Australian new car buyers, one on novated leasing and battery electric vehicle choice and one on home batteries and plug in vehicle choice.

Data

The survey data are not included. They are available from the Australian Data Archive under its conditions of use:

Behavioural Economics Team of the Australian Government, 2026. Electric Vehicle Survey 2025 [dataset]. ADA Dataverse, V1. https://doi.org/10.26193/HQIWIL

The script reads the Stata file 2_EVS_2025_STATA_100340.dta from that release.

Requirements

Python 3.12, numpy 2.5.4 and pandas 3.1.1.

Usage

pip install -r requirements.txt
python analysis.py 2_EVS_2025_STATA_100340.dta output

The run uses 20 imputations, 10 cycles and a fixed seed, and takes about a minute.

Output

results.csv     model estimates
tables.csv      descriptive tables
audit.csv       results and table cells withheld, with the reason
run-log.txt     run details

No cell holding 1 to 4 respondents is shown.

Licence

MIT, see LICENSE.
