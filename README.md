## Important to read first!
This repository was provided by the Swiss Sailing Team (SST) and then changed for the fall 2025 semester project. To see anything related to what the SST originally did, it is highly recommended to use the original code as for this project, many things were changed and therefore maybe not work anymore as intended. For this reason it is important to follow first exactly these instructions:

**Instructions:**
1. When running the Code, you should be in the "FormulaKiteAnalysis" folder
2. Open the "Straight Run" folder (all models are currently saved there, the maneuver models and the straight line models)
3. In the "Straight Run" folder, open the "merge_all.ipynb" file and run both cells, it should create two CSV files
4. Still in the "Straight Run" folder, open the "addsenseboarddata.ipynb" file and run both cells, it should create two CSV files
5. Still in the "Straight Run" folder, open the "merge_all_maneuvers.ipynb" file and run both cells, it should create two CSV files
6. Still in the "Straight Run" folder, open the "addsenseboarddata_maneuvers.ipynb" file and run the cell, it should create two CSV files
7. For the polynomial regression models, the random forest regression model and the MLP regression model which are used to model straight lines, open the "analysis_senseboard.ipynb" file in the "Straight Run" folder and run only the first three cells. It should create the models and plot the results and graphs. All the other cells which are below this can be ignored.
8. For the LSTM model which is used for the maneuvers (and was also tried for the straight lines), open the "analysis_senseboard_maneuvers.ipynb" file in the "Straight Run" folder and run only the first three cells. It should create the models and plot the results and graphs. All the other cells which are below this can be ignored.


# Formula Kite Data Analysis  

This repository contains the datasets and analyses from the **Formula Kite testing campaign** held in **Port Camargue (France), June 6–11, 2025**.  
The project focuses on two main aspects of performance:  
- Straight runs (upwind & downwind speed testing)  
- Maneuvers (tacks & gybes)  

---

## Repository Structure  

For both Maneuvers and Straight lines, the data structure always includes:  
- **CSV files** (`Gian.csv`, `Karl.csv`, `SenseBoard.csv`) containing Vakaros measurements for each run  
- **SenseBoard logs** (`SenseBoard_log_modified_… .xlsx`) with data of the senseboard (especially load cells) covering the entire session (by day and not by run) 
- **Interview files** (`Interview … .xlsx`) providing complementary information such as total weight, equipment setup, and other contextual details  

```
FormulaKiteDataAnalysis/
├── README.md
├── Data_Sailnjord/              # processed datasets ready for Python analysis
│   ├── Maneuvers/
│   │   ├── 08_06/
│   │   │   ├── Gian/ ── 08_06_Run{1..5}/ (SenseBoard.csv)
│   │   │   ├── Karl/ ── 08_06_Run{1..6}/ (Karl Maeder.csv)
│   │   │   ├── senseboard_log/ (SenseBoard_log_modified_250608.xlsx)
│   │   │   └── Interview and equipment/ (Interview Karl 250608.xlsx | Interview SenseBoard 250608.xlsx)
│   │   └── 11_06/
│   │       ├── Gian/ ── 11_06_Run{1..5}/ (Gian Stragiotti.csv | SenseBoard.csv)
│   │       ├── Karl/ ── 11_06_Run{1..6}/ (Karl Maeder.csv)
│   │       ├── senseboard_log/ (…250611….xlsx)
│   │       └── Interview and equipment/ (…250611….xlsx)
│   │
│   └── Straight_lines/
│       ├── 06_06/ ── Interview and equipment + senseboard_log + 06_06_Run{1..8}/ (Gian|Karl|SenseBoard.csv)
│       ├── 07_06/ ── Interview and equipment + senseboard_log + 07_06_Run{1..10}/ (Gian|Karl|SenseBoard.csv)
│       ├── 09_06/ ── Interview and equipment + senseboard_log + 09_06_Run{1..11}/ (Karl|SenseBoard.csv)
│       └── 10_06/ ── Interview and equipment + senseboard_log + 10_06_Run{1..10}/ (Gian|Karl|SenseBoard.csv)
│
├── Maneuvers/
│   ├── analysis notebooks & scripts (addsenseboarddata.ipynb, MainCOG.ipynb,
│   │   Report_*_*.ipynb, cog_analysis.py, report_fct.py, Report_with_eval.py…)
│   ├── aggregated data (all_data*.csv, summary*.json)
│   ├── old/ (legacy notebooks)
│   └── __pycache__/
│
├── Straight Run/
│   ├── analysis notebooks (MainReport.ipynb, analysis*.ipynb, *ttest.ipynb…)
│   ├── scripts (analysis.py, cog_analysis.py, report_fct.py, merge_all.ipynb…)
│   ├── aggregated data (all_data*.csv, summary*.json)
│   ├── archives/ (rendered reports, html/pdf, older versions)
│   └── __pycache__/
│
├── Test Kite Port Camargue/     # pre-Python processed materials
│   ├── campaign documents (equipment lists, protocols, pilot logs)
│   ├── Raw data/ organized by Day1..Day6
│   │   ├── SenseBoard bin/ (raw .bin files)
│   │   ├── SenseBoard post-processing/ (scripts + _imu_log_*.csv, test_forces_*.csv)
│   │   ├── Vakaros csv/ (raw exports)
│   │   ├── Vakaros post-processing/ (Cells Renamed/*, Lines/*.xlsx)
│   │   └── Wind and Marks/ (wind & marks logs *.csv)
│   └── Detrending filter/ (scripts + correction spreadsheets)
│
└── __pycache__/
```
