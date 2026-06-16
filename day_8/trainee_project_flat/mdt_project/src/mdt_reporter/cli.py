import argparse
from pathlib import Path  # <-- 1. Import Path from the built-in pathlib library
from mdt_reporter.report import ClinicalReport

def main():
    parser = argparse.ArgumentParser(description="Generate MDT JSON/HTML reports with Safe Filtering.")
    parser.add_argument("--patient", required=True, help="Patient NHS Number")
    parser.add_argument("--vcf", required=True, help="Path to VCF file")
    parser.add_argument("--out", required=True, help="Output JSON path")
    # Add optional overrides for the supervisor's thresholds 
    parser.add_argument("--min-dp", type=float, default=50.0, help="Minimum Depth")
    parser.add_argument("--min-mq", type=float, default=40.0, help="Minimum Mapping Quality")
    
    args = parser.parse_args()
    
    report = ClinicalReport(patient_id=args.patient)
    # Feed the terminal arguments into our OOP engine
    report.load_variants_from_vcf(
        args.vcf, 
        min_qual=0.0, 
        min_dp=args.min_dp, 
        min_mq=args.min_mq
    )
    
    if len(report.variants) == 0:
        report.add_qc_flag("No variants passed quality thresholds.")
        

    #pathiolib is a modern, user friendly way to handle file paths. It abstracts away OS differences and makes code cleaner.
    # 2. Convert the user's string argument into a smart Path object
    out_path = Path(args.out)
    
    # 3. Write the JSON file. (Modern Python's open() function natively accepts Path objects!)
    json_output = out_path.with_suffix('.json')  # Ensure the output has a .json extension
    report.to_json(json_output)
    
    # 4. Safely swap the extension to .html, no matter what extension the user originally typed
    html_output = out_path.with_suffix('.html')
    
    # 5. Write the HTML file
    report.to_html(html_output)
    
    print(f"Reports successfully generated:\n - JSON: {json_output}\n - HTML: {html_output}")

if __name__ == "__main__":
    main()