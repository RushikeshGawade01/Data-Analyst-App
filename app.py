from flask import Flask, render_template, request
import pandas as pd
from utils import cleaning, regression, clustering, naive_bayes, visualization
from flask import send_file
import os
from flask import redirect, url_for
import matplotlib
matplotlib.use('Agg')  # Set non-interactive backend to avoid threading issues

app = Flask(__name__)

# Store dataset globally (for demo purpose only)
dataframe = None
# Persist last-used column choices for stability across cleaning
last_choices = {
    'regression_target': None,
    'nb_target': None
}

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/upload', methods=['POST'])
def upload():
    global dataframe
    try:
        file = request.files['dataset']
        if not file or file.filename == '':
            return render_template('results.html',
                                   title="Upload Error",
                                   results={'interpretation': "<strong>Error:</strong> No file selected. Please choose a CSV or Excel file."},
                                   tables=[])
        
        if file.filename.endswith('.csv'):
            dataframe = pd.read_csv(file)
        elif file.filename.endswith(('.xlsx', '.xls')):
            dataframe = pd.read_excel(file)
        else:
            return render_template('results.html',
                                   title="Upload Error",
                                   results={'interpretation': "<strong>Error:</strong> Unsupported file format. Please upload a CSV or Excel file."},
                                   tables=[])
        
        # Check if dataframe is empty
        if dataframe.empty:
            return render_template('results.html',
                                   title="Upload Error",
                                   results={'interpretation': "<strong>Error:</strong> The uploaded file is empty or could not be read properly."},
                                   tables=[])
        
        # reset choices on new upload
        last_choices['regression_target'] = None
        last_choices['nb_target'] = None
        
        return render_template('results.html',
                               title="Dataset Preview",
                               tables=[dataframe.head().to_html(classes="table table-bordered table-hover")])
    except Exception as e:
        logging.error(f"Error in upload route: {e}")
        return render_template('results.html',
                               title="Upload Error",
                               results={'interpretation': f"<strong>Error:</strong> Failed to process the uploaded file: {str(e)}"},
                               tables=[])

@app.route('/clean')
def clean():
    global dataframe
    # Preserve chosen targets if present in the dataset
    keep_cols = [c for c in [last_choices['regression_target'], last_choices['nb_target']] if c]
    dataframe, report = cleaning.run_cleaning(dataframe, keep_columns=keep_cols)
    # Save cleaned dataset for download
    os.makedirs('static', exist_ok=True)
    cleaned_path = 'static/cleaned_dataset.csv'
    dataframe.to_csv(cleaned_path, index=False)
    # Build a concise table for missing before/after
    try:
        missing_table_rows = []
        for col in dataframe.columns:
            before = report['missing_before_by_column'].get(col, 0)
            after = report['missing_after_by_column'].get(col, 0)
            missing_table_rows.append({'Column': col, 'Missing Before': before, 'Missing After': after})
        import pandas as pd
        missing_table = pd.DataFrame(missing_table_rows).to_html(classes="table table-bordered table-hover", index=False)
        tables = [missing_table]
    except Exception:
        tables = []
    # Compose interpretation area
    results = {
        'interpretation': (
            f"Original: {report['original_shape']} → Cleaned: {report['cleaned_shape']}<br>"
            f"Missing values: {report['missing_before_total']} → {report['missing_after_total']}<br>"
            f"Duplicates removed: {report['duplicates_removed']}<br>"
            f"Dropped columns: {', '.join(report['dropped_columns']) if report['dropped_columns'] else 'None'}<br>"
            f"<br>{report['interpretation']}"
        )
    }
    return render_template('results.html',
                           title="Data Cleaning Report",
                           tables=tables,
                           results=results,
                           images=None)

@app.route('/download/cleaned')
def download_cleaned():
    path = 'static/cleaned_dataset.csv'
    if os.path.exists(path):
        return send_file(path, as_attachment=True)
    return "No cleaned dataset found. Please run cleaning first.", 404

@app.route('/summary')
def summary():
    global dataframe
    summary_stats = dataframe.describe(include="all").to_html(classes="table table-striped")
    # Generate multiple visuals
    heatmap_path = visualization.plot_correlation_heatmap(dataframe)
    hist_path = visualization.plot_histograms(dataframe)
    box_path = visualization.plot_boxplots(dataframe)
    cat_path = visualization.plot_categorical_distribution(dataframe)
    images = [p for p in [heatmap_path, hist_path, box_path, cat_path] if p]
    # Auto insights + conclusion
    insights = visualization.generate_summary_insights(dataframe)
    results = {
        'interpretation': insights
    }
    return render_template('results.html',
                           title="Summary & Insights",
                           tables=[summary_stats],
                           results=results,
                           images=images)

@app.route('/regression')
def regression_route():
    global dataframe
    try:
        # Allow target override via query parameter to keep consistency
        target = request.args.get('target') or last_choices['regression_target']
        if target:
            last_choices['regression_target'] = target
        results, images = regression.run_regression(dataframe, target=target)
        
        # Check if results contain an error
        if isinstance(results, dict) and 'error' in results:
            return render_template('results.html',
                                   title="Linear Regression - Error",
                                   results={'interpretation': f"<strong>Error:</strong> {results['error']}"},
                                   images=None)
        
        if 'target' in results:
            last_choices['regression_target'] = results['target']
        return render_template('results.html',
                               title="Linear Regression",
                               results=results,
                               images=images)
    except Exception as e:
        logging.error(f"Error in regression route: {e}")
        return render_template('results.html',
                               title="Linear Regression - Error",
                               results={'interpretation': f"<strong>Error:</strong> An unexpected error occurred: {str(e)}"},
                               images=None)

@app.route('/clustering')
def clustering_route():
    global dataframe
    try:
        k = int(request.args.get('k')) if request.args.get('k') else 3
    except ValueError:
        k = 3
    
    try:
        results, plot_path = clustering.run_kmeans(dataframe, n_clusters=k)
        
        # Check if results contain an error
        if isinstance(results, dict) and 'error' in results:
            return render_template('results.html',
                                   title="K-Means Clustering - Error",
                                   results={'interpretation': f"<strong>Error:</strong> {results['error']}"},
                                   images=None)
        
        images = results.get('images') if isinstance(results, dict) else ([plot_path] if plot_path else None)
        return render_template('results.html',
                               title="K-Means Clustering",
                               results=results,
                               images=images)
    except Exception as e:
        logging.error(f"Error in clustering route: {e}")
        return render_template('results.html',
                               title="K-Means Clustering - Error",
                               results={'interpretation': f"<strong>Error:</strong> An unexpected error occurred: {str(e)}"},
                               images=None)

@app.route('/naive_bayes')
def nb_route():
    global dataframe
    try:
        # Allow target override via query parameter to keep consistency
        target = request.args.get('target')
        if target:
            last_choices['nb_target'] = target
        results = naive_bayes.run_nb(dataframe, target=target or last_choices['nb_target'])
        
        # Check if results contain an error
        if isinstance(results, dict) and 'error' in results:
            return render_template('results.html',
                                   title="Naive Bayes Classification - Error",
                                   results={'interpretation': f"<strong>Error:</strong> {results['error']}"},
                                   images=None)
        
        if isinstance(results, dict) and 'target' in results:
            last_choices['nb_target'] = results['target']
        image_list = results.get('images') if isinstance(results, dict) else None
        return render_template('results.html',
                               title="Naive Bayes Classification",
                               results=results,
                               images=image_list)
    except Exception as e:
        logging.error(f"Error in naive_bayes route: {e}")
        return render_template('results.html',
                               title="Naive Bayes Classification - Error",
                               results={'interpretation': f"<strong>Error:</strong> An unexpected error occurred: {str(e)}"},
                               images=None)

@app.route('/configure')
def configure():
    global dataframe
    if dataframe is None:
        return redirect(url_for('index'))
    numeric_cols = dataframe.select_dtypes(include='number').columns.tolist()
    categorical_cols = dataframe.select_dtypes(include='object').columns.tolist()
    return render_template('configure.html',
                           title="Configure Analysis",
                           numeric_cols=numeric_cols,
                           categorical_cols=categorical_cols,
                           last_choices=last_choices)

if __name__ == "__main__":
    import logging
    import sys
    
    # Set up logging to catch errors
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler('app.log'),
            logging.StreamHandler(sys.stdout)
        ]
    )
    
    try:
        print("Starting Data Analyst Flask App...")
        print("Server will run at: http://127.0.0.1:5000")
        print("Press Ctrl+C to stop the server")
        print("-" * 50)
        
        # More stable configuration
        app.run(
            host='127.0.0.1',
            port=5000,
            debug=False,  # Set to False for stability
            use_reloader=False,  # Disable auto-reloader to prevent crashes
            threaded=True
        )
    except Exception as e:
        logging.error(f"Server crashed: {e}")
        print(f"Error: {e}")
        input("Press Enter to exit...")
