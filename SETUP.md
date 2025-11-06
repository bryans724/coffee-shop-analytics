# Setup Instructions

## Prerequisites
- Python 3.8 or higher
- Git (for cloning the repository)

## Initial Setup

### 1. Clone the Repository
```bash
git clone https://github.com/bryans724/coffee-shop-analytics.git
cd coffee-shop-analytics
```

### 2. Create Virtual Environment
```bash
# Create virtual environment
python -m venv .venv

# Activate it
# On macOS/Linux:
source .venv/bin/activate

# On Windows:
.venv\Scripts\activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Add Sample Data
Place your `sample_transactions_sanitized.csv` file in the `data/raw/` directory.

The file should have these columns:
- Date
- Time
- Transaction ID
- Net Sales
- Gross Sales
- Item
- Category
- Customer ID
- Modifiers Applied
- Discounts
- Tax

## Running the Analysis

Run the scripts in order:

```bash
# Step 1: Load and clean data
python scripts/Step_1_Load_and_Explore_Data.py

# Step 2: Exploratory analysis
python scripts/Step_2_Exploratory_Data_Analysis.py

# Step 3: Customer segmentation (RFM)
python scripts/Step_3_Customer_Segmentation.py

# Step 4: Forecasting and dashboard prep
python scripts/Step_4_Forecasting_Dashboard_Prep.py
```

## Output

After running the scripts, you'll find:
- **Processed data:** `data/processed/` - cleaned and aggregated CSV files
- **Visualizations:** `visuals/` - charts and graphs (PNG files)

## Working with Real Data (Private)

To work with your own data while keeping it private:
1. Place real data files in `data/real/` (this directory is gitignored)
2. The scripts will look for data in `data/raw/` by default
3. You can modify the path in each script if needed

## Troubleshooting

**Issue: "No CSV files found"**
- Ensure `sample_transactions_sanitized.csv` is in `data/raw/`
- Check that the file name matches exactly

**Issue: "Module not found"**
- Make sure your virtual environment is activated
- Run `pip install -r requirements.txt` again

**Issue: Charts not displaying**
- The scripts auto-save all charts to `visuals/`
- You don't need to manually save them
