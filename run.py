"""
Utility script to run the complete pipeline
"""

import os
import sys
import subprocess
from datetime import datetime


def print_header(text):
    """Print formatted header"""
    print("\n" + "="*80)
    print(f" {text}")
    print("="*80 + "\n")


def check_dependencies():
    """Check if all dependencies are installed"""
    print_header("Checking Dependencies")
    
    required_packages = [
        'pandas', 'numpy', 'sklearn', 'lightgbm', 
        'xgboost', 'shap', 'matplotlib', 'seaborn', 'streamlit'
    ]
    
    missing = []
    for package in required_packages:
        try:
            __import__(package if package != 'sklearn' else 'sklearn')
            print(f"✓ {package}")
        except ImportError:
            print(f"✗ {package} - NOT FOUND")
            missing.append(package)
    
    if missing:
        print(f"\n❌ Missing packages: {', '.join(missing)}")
        print("\nInstall with: pip install -r requirements.txt")
        return False
    
    print("\n✅ All dependencies installed!")
    return True


def check_data_file():
    """Check if data file exists"""
    print_header("Checking Data File")
    
    if os.path.exists('Database.csv'):
        file_size = os.path.getsize('Database.csv') / (1024 * 1024)  # MB
        print(f"✓ Database.csv found ({file_size:.2f} MB)")
        return True
    else:
        print("✗ Database.csv NOT FOUND")
        print("\nPlease ensure Database.csv is in the project root directory.")
        return False


def run_training():
    """Run the training pipeline"""
    print_header("Running Training Pipeline")
    
    start_time = datetime.now()
    
    try:
        subprocess.run([sys.executable, 'train.py'], check=True)
        
        end_time = datetime.now()
        duration = (end_time - start_time).total_seconds()
        
        print(f"\n✅ Training completed successfully in {duration:.2f} seconds ({duration/60:.2f} minutes)")
        return True
    
    except subprocess.CalledProcessError:
        print("\n❌ Training failed! Check error messages above.")
        return False
    except KeyboardInterrupt:
        print("\n⚠️ Training interrupted by user.")
        return False


def launch_dashboard():
    """Launch the Streamlit dashboard"""
    print_header("Launching Dashboard")
    
    print("Starting Streamlit dashboard...")
    print("The dashboard will open in your default browser.")
    print("\nPress Ctrl+C to stop the dashboard.\n")
    
    try:
        subprocess.run([sys.executable, '-m', 'streamlit', 'run', 'dashboard.py'])
    except KeyboardInterrupt:
        print("\n\n✅ Dashboard stopped.")


def show_menu():
    """Display interactive menu"""
    while True:
        print_header("Renewable Energy Demand Forecasting System")
        
        print("1. Run Training Pipeline")
        print("2. Launch Dashboard")
        print("3. Run Training + Launch Dashboard")
        print("4. Check Dependencies")
        print("5. View Project Structure")
        print("6. Exit")
        
        choice = input("\nEnter your choice (1-6): ").strip()
        
        if choice == '1':
            if check_data_file():
                run_training()
            input("\nPress Enter to continue...")
        
        elif choice == '2':
            # Check if outputs exist
            if not os.path.exists('outputs/predictions.csv'):
                print("\n⚠️ No training outputs found!")
                print("Please run training first (Option 1).")
                input("\nPress Enter to continue...")
            else:
                launch_dashboard()
        
        elif choice == '3':
            if check_data_file():
                if run_training():
                    input("\nPress Enter to launch dashboard...")
                    launch_dashboard()
            input("\nPress Enter to continue...")
        
        elif choice == '4':
            check_dependencies()
            input("\nPress Enter to continue...")
        
        elif choice == '5':
            show_project_structure()
            input("\nPress Enter to continue...")
        
        elif choice == '6':
            print("\n👋 Goodbye!\n")
            break
        
        else:
            print("\n❌ Invalid choice. Please enter 1-6.")
            input("\nPress Enter to continue...")


def show_project_structure():
    """Display project structure"""
    print_header("Project Structure")
    
    structure = """
Energy_Consumption/
│
├── 📄 Database.csv              - Input data (5-minute intervals)
├── 🚀 train.py                  - Main training pipeline
├── 📊 dashboard.py              - Streamlit dashboard
├── 🔧 run.py                    - This utility script
├── 📦 requirements.txt          - Python dependencies
│
├── 📁 src/                      - Source code modules
│   ├── preprocessing.py         - Data cleaning & preparation
│   ├── feature_engineering.py  - Feature creation
│   ├── model_training.py        - LightGBM & XGBoost training
│   ├── evaluation.py            - Metrics & visualizations
│   ├── explainability.py        - SHAP analysis
│   └── forecasting.py           - Short-term predictions
│
├── 📁 outputs/                  - Generated after training
│   ├── models/                  - Trained models (.pkl)
│   ├── plots/                   - Visualizations (.png)
│   └── *.csv                    - Predictions & forecasts
│
└── 📚 Documentation/
    ├── README.md                - Full documentation
    ├── ARCHITECTURE.md          - System design
    ├── QUICKSTART.md            - Getting started
    └── PROJECT_SUMMARY.md       - Project overview
    """
    
    print(structure)


def main():
    """Main function"""
    print("\n" + "="*80)
    print("  AI-Based Renewable Energy Demand Forecasting System")
    print("  Utility Runner Script")
    print("="*80)
    
    # Quick check
    if not check_dependencies():
        print("\n⚠️ Please install dependencies first: pip install -r requirements.txt")
        return
    
    # Show menu
    show_menu()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n👋 Goodbye!\n")
    except Exception as e:
        print(f"\n❌ An error occurred: {str(e)}")
        print("\nPlease check the error message and try again.")
