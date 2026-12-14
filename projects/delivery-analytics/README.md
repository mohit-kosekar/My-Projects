[All projects](../../README.md) / 16

# Food delivery operations

**Which zone and shift have the highest late rate, and where is time spent?**

Generate 3,000 deliveries and aggregate preparation, travel time and late orders with SQLite. Export a Power BI compatible CSV with measures weighted by order count.

## Result on synthetic examples

West dinner had the highest late rate at 40.86%. Its average prep time was 18.67 minutes versus 12.14 at lunch. Average travel time changed by less than half a minute.

## Reproduce

From the repository root with Python 3.12, install the core environment once.

```bash
python -m pip install -r requirements.txt
python run.py delivery-analytics
```

[Implementation](main.py) · [Recorded output](results.json)

## Explore the scorecard

Open [scorecard.csv](scorecard.csv) in Power BI and create the four measures in [Measures.dax](Measures.dax). Use zone for rows, shift for columns and weighted late rate for values. Pair the matrix with a bar chart of prep and travel times. The included files are a CSV and DAX measures, with no proprietary workbook.

From this folder, regenerate the CSV with `python -c "from main import scorecard; scorecard().to_csv('scorecard.csv',index=False)"`.

## Limitations

The simulation injects a prep delay. The summary cannot establish its cause in a real delivery network. Weighted metrics have minor rounding error from the exported CSV.
