# !pip install vcfpy
import json
import vcfpy
import pandas as pd
import plotly.express as px
from datetime import datetime
from jinja2 import Environment, PackageLoader, select_autoescape


class ClinicalReport:
    """
    Manages the state of a patient's genomic report for MDT (Multi-Disciplinary Team) review.
    
    This class acts as a container for all variant data and QC information
    associated with a single patient. It handles:
      - Parsing and filtering variants from a VCF file
      - Storing QC warnings without crashing the pipeline
      - Exporting the report in JSON (machine-readable) or HTML (clinician-readable) format
    """

    def __init__(self, patient_id: str, assembly: str = "GRCh38"):
        """
        Initialises a blank report for a given patient.
        
        Args:
            patient_id: Unique identifier for the patient (e.g. NHS number or lab ID)
            assembly:   Reference genome assembly used (default GRCh38)
        """
        self.patient_id = patient_id
        self.assembly = assembly
        self.date_generated = datetime.now().strftime("%Y-%m-%d")  # Timestamp for audit trail
        self.variants = []    # Will hold one dict per passing variant
        self.qc_flags = []    # Will hold warning strings for any QC failures
        self.vcf_path = None

    
    def load_variants_from_vcf(
        self, vcf_path: str,
        min_qual=0.0,   # Minimum variant quality score
        min_dp=50.0,    # Minimum read depth — low depth = unreliable calls
        max_fs=60.0,    # Maximum Fisher Strand bias — high FS = strand artefact
        min_mq=40.0,    # Minimum mapping quality — low MQ = reads mapped incorrectly
        min_af=0.05     # Minimum allele frequency — below 5% likely to be noise
    ):
        """
        Parses a VCF file using vcfpy and applies clinical-grade quality filters.
        
        Each record is evaluated against five QC thresholds before being accepted.
        Records that fail any threshold are silently skipped.
        Any file-level parsing errors are caught and stored as QC flags rather
        than crashing the pipeline — important for robustness in a clinical setting.
        
        Args:
            vcf_path: Absolute or relative path to the input VCF file
            min_qual: Minimum QUAL field value (Phred-scaled variant quality)
            min_dp:   Minimum depth of coverage at the variant site
            max_fs:   Maximum Fisher Strand bias score (lower = less strand bias)
            min_mq:   Minimum RMS mapping quality of reads covering the site
            min_af:   Minimum allele frequency of the alternate allele
        """
        self.vcf_path = vcf_path 
        
        try:
            reader = vcfpy.Reader.from_path(vcf_path)

            for record in reader:

                # Extract QUAL from the record — default to 0.0 if absent
                qual = record.QUAL if record.QUAL is not None else 0.0
                info = record.INFO

                def get_metric(key):
                    """
                    Safely extracts a numeric value from the INFO dictionary.
                    
                    VCF INFO fields can be scalars or lists depending on the caller.
                    This helper normalises both to a single float, returning 0.0
                    if the field is absent — preventing downstream type errors.
                    """
                    val = info.get(key)
                    if val is None:
                        return 0.0
                    if isinstance(val, list) and len(val) > 0:
                        return float(val[0])   # Take first element if multi-value field
                    return float(val)

                # --- Extract the four clinical QC metrics from INFO ---
                mq = get_metric('MQ')   # Mapping quality
                dp = get_metric('DP')   # Read depth
                fs = get_metric('FS')   # Fisher strand bias
                af = get_metric('AF')   # Allele frequency

                # --- Apply threshold filters with conditional fallback ---
                # If a metric is 0 (absent/missing), we pass it through rather than
                # incorrectly failing the record — absence of data ≠ failing QC
                pass_mq = (mq >= min_mq) if mq > 0 else True
                pass_dp = (dp >= min_dp) if dp > 0 else True
                pass_fs = (fs <= max_fs) if fs > 0 else True   # Note: FS is an upper bound
                pass_af = (af >= min_af) if af > 0 else True

                # Only process this record if ALL filters are satisfied
                if qual >= min_qual and pass_mq and pass_dp and pass_fs and pass_af:

                    # --- Gene name extraction ---
                    # VCF files from different sources use different INFO field names.
                    # We check in priority order: GENE (DRAGEN) > GENEINFO (ClinVar) > SVTYPE (SVs)
                    feature_name = "Unknown"

                    if "GENE" in info:
                        # DRAGEN pipeline format: GENE is a direct string or list
                        feature_name = info["GENE"][0] if isinstance(info["GENE"], list) else info["GENE"]

                    elif "GENEINFO" in info:
                        # ClinVar format: GENEINFO is 'SYMBOL:ID' — we only want the symbol
                        raw_gene = info["GENEINFO"][0] if isinstance(info["GENEINFO"], list) else info["GENEINFO"]
                        feature_name = str(raw_gene).split(':')[0]

                    elif "SVTYPE" in info:
                        # Structural variant — no gene name, so describe the SV type instead
                        sv = info["SVTYPE"][0] if isinstance(info["SVTYPE"], list) else info["SVTYPE"]
                        feature_name = f"SV: {sv}"

                    # --- Format the ALT allele(s) as a comma-separated string ---
                    # vcfpy returns ALT as a list of objects with a .value attribute
                    alt_str = ",".join([a.value for a in record.ALT]) if record.ALT else ""

                    # --- Build a clean structured dictionary for this variant ---
                    # This is the canonical format used by both JSON and HTML export
                    clean_variant = {
                        "gene":     feature_name,
                        "position": f"{record.CHROM}:{record.POS}",   # e.g. "chr17:43044295"
                        "change":   f"{record.REF}>{alt_str}",         # e.g. "A>T"
                        "quality":  round(qual, 2),
                        "af":       round(af, 4),
                        "mq":       round(mq, 2),
                        "dp":       int(dp),
                        "fs":       round(fs, 2)
                    }

                    # Append to the report's variant list
                    self.variants.append(clean_variant)

        except Exception as e:
            # Catch any file-level error (missing file, malformed VCF, etc.)
            # Store as a QC flag rather than raising — keeps the pipeline running
            self.add_qc_flag(f"Failed to parse VCF: {e}")


    def add_qc_flag(self, flag_message: str):
        """
        Appends a warning message to the QC flag list.
        
        Used instead of raising exceptions so that a single bad record or file
        does not abort the entire report generation. All flags are surfaced in
        both JSON and HTML outputs for clinician review.
        
        Args:
            flag_message: Human-readable description of the QC issue
        """
        self.qc_flags.append(f"WARNING: {flag_message}")


    def to_json(self, filepath: str):
        """
        Exports the report state to a structured JSON file.
        
        Useful for downstream programmatic consumption — e.g. LIMS integration,
        audit logging, or feeding into a secondary analysis pipeline.
        
        Output structure:
            {
                "metadata":            { patient, assembly, date },
                "qc_warnings":         [ list of warning strings ],
                "variants_for_review": [ list of variant dicts ]
            }
        
        Args:
            filepath: Path to write the JSON output file
        """
        payload = {
            "metadata": {
                "patient":  self.patient_id,
                "assembly": self.assembly,
                "date":     self.date_generated
            },
            "qc_warnings":         self.qc_flags,
            "variants_for_review": self.variants
        }
        with open(filepath, 'w') as f:
            json.dump(payload, f, indent=4)


    def to_html(self, filepath: str):
        """
        Renders a clinician-facing HTML MDT report using a Jinja2 template.
        
        Jinja2 is used rather than f-strings or manual HTML construction because:
          - It separates logic from presentation (the template handles layout)
          - It auto-escapes HTML to prevent injection from malformed VCF content
          - Templates can be updated by non-developers without touching Python code
        
        The rendered file is suitable for direct presentation in an MDT meeting
        or archiving in a patient record system.
        
        Args:
            filepath: Path to write the rendered HTML output file
        """
        # Initialise the Jinja2 environment, pointing it at the templates directory
        # inside the mdt_reporter package. autoescape prevents XSS from VCF content.
        env = Environment(
            loader=PackageLoader("mdt_reporter", "templates"),
            autoescape=select_autoescape(['html', 'xml'])
        )

        # Load the specific template file from the templates directory
        template = env.get_template("report_template.html")

        # Package metadata separately for cleaner template variable naming
        metadata = {
            "patient":  self.patient_id,
            "assembly": self.assembly,
            "date":     self.date_generated
        }

        # Render the template — Jinja2 substitutes {{ variables }} with real values
        rendered_html = template.render(
            metadata=metadata,
            qc_warnings=self.qc_flags,
            variants=self.variants,
            quality_plot=self.generate_population_af_plot()
        )

        # Write the rendered HTML string to disk
        with open(filepath, 'w') as f:
            f.write(rendered_html)

    def generate_population_af_plot(self):
        """
        Parses population-stratified AF fields from the VCF INFO column and
        visualises allele frequency variation across global populations per variant.
        Uses a grouped bar chart — one bar per population per variant.
        """
        import vcfpy
        import plotly.graph_objects as go
        import pandas as pd

        # Population codes and display labels
        populations = {
            'AF_EAS': 'East Asian',
            'AF_AMR': 'American',
            'AF_EUR': 'European',
            'AF_AFR': 'African',
            'AF_SAS': 'South Asian'
        }

        records_data = []

        try:
            reader = vcfpy.Reader.from_path(self.vcf_path)

            for record in reader:
                info = record.INFO

                # Build a short label for this variant e.g. "chr21:5030578 C>T"
                alt_str = ",".join([a.value for a in record.ALT]) if record.ALT else "?"
                variant_label = f"{record.CHROM}:{record.POS} {record.REF}>{alt_str}"

                row = {"variant": variant_label}

                for af_key, pop_label in populations.items():
                    val = info.get(af_key, 0.0)
                    if isinstance(val, list):
                        val = val[0] if val else 0.0
                    row[pop_label] = float(val)

                records_data.append(row)

        except Exception as e:
            return f"<p>Error reading VCF: {e}</p>"

        if not records_data:
            return "<p>No variant data found.</p>"

        df = pd.DataFrame(records_data)

        # If many variants, take top 30 by max AF across populations for readability
        pop_labels = list(populations.values())
        df['max_af'] = df[pop_labels].max(axis=1)
        df = df.sort_values('max_af', ascending=False).head(30)

        # Build one bar trace per population
        fig = go.Figure()

        colours = {
            'East Asian':  '#636EFA',
            'American':    '#EF553B',
            'European':    '#00CC96',
            'African':     '#AB63FA',
            'South Asian': '#FFA15A'
        }

        for pop in pop_labels:
            fig.add_trace(go.Bar(
                name=pop,
                x=df['variant'],
                y=df[pop],
                marker_color=colours[pop],
                hovertemplate=(
                    f"<b>{pop}</b><br>"
                    "Variant: %{x}<br>"
                    "AF: %{y:.4f}<extra></extra>"
                )
            ))

        fig.update_layout(
            barmode='group',
            title="Allele Frequency by Population (Top 30 Variants by Max AF)",
            xaxis=dict(
                title="Variant",
                tickangle=-45,
                tickfont=dict(size=9)
            ),
            yaxis=dict(
                title="Allele Frequency",
                range=[0, 1]
            ),
            legend=dict(title="Population"),
            plot_bgcolor="#f8f9fa",
            paper_bgcolor="white",
            height=550,
            margin=dict(b=160)   # extra bottom margin for rotated labels
        )

        return fig.to_html(full_html=False)

