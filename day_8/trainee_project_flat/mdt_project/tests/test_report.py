from src.mdt_reporter.report import ClinicalReport

def test_report_initialization():
    """Tests that a new report starts with the correct patient ID and empty data."""
    # 1. Arrange & Act: Construct a living object inside memory from our blueprint class
    report = ClinicalReport(patient_id="NHS-111222")

    # 2. Assert: Interrogate the object's memory (internal state attributes)
    assert report.patient_id == "NHS-111222"
    assert report.assembly == "GRCh38"  # Clinically defaults to GRCh38 mapping build
    assert len(report.variants) == 0    # Should start completely clear of data records
    assert len(report.qc_flags) == 0    # Should start clean of diagnostic warnings

def test_add_qc_flag():
    """Tests that adding a QC flag successfully updates the internal list."""
    # 1. Arrange: Initialize a baseline reporting environment
    report = ClinicalReport(patient_id="NHS-333444")

    # 2. Act: Trigger the target class method to mutate state data
    report.add_qc_flag("Low coverage in BRCA1")
    report.add_qc_flag("Missing FORMAT column")

    # 3. Assert: Verify the object successfully tracked updates over time
    assert len(report.qc_flags) == 2
    assert "BRCA1" in report.qc_flags[0]

def test_safe_filtering_logic(tmp_path):
    """
    Tests that low-depth variants are filtered out,
    but missing-depth Structural Variants are safely bypassed.
    """
    # 1. Arrange: Set up our local mock workspace layout using the fixture
    temp_vcf = tmp_path / "test_filter.vcf"

    # Create controlled sample variations to check boundary threshold conditions
    vcf_lines = [
        "##fileformat=VCFv4.2",
        "##INFO=<ID=DP,Number=1,Type=Integer,Description=\"Depth\">",
        "##INFO=<ID=GENE,Number=1,Type=String,Description=\"Gene\">",
        "##INFO=<ID=SVTYPE,Number=1,Type=String,Description=\"SV Type\">",
        "##FORMAT=<ID=GT,Number=1,Type=String,Description=\"Genotype\">",
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tSAMPLE",
        "chr1\t100\t.\tA\tT\t50.0\tPASS\tDP=10;GENE=BRCA1\tGT\t0/1",   # Fails Depth (<50)
        "chr1\t200\t.\tC\tG\t50.0\tPASS\tDP=100;GENE=TP53\tGT\t0/1",  # Passes Depth (>50)
        "chr1\t300\t.\tA\t<INS>\t50.0\tPASS\tSVTYPE=INS\tGT\t0/1"     # Structural Variant: Safely bypassed!
    ]

    # Write our short mock dataset code out to disk
    with open(temp_vcf, "w", newline="\n") as f:
        f.write("\n".join(vcf_lines) + "\n")

    report = ClinicalReport(patient_id="NHS-FILTER-TEST")

    # 2. Act: Ingest file variables directly into the filtering engine
    report.load_variants_from_vcf(str(temp_vcf), min_dp=50.0, min_qual=0.0)

    # 3. Assert: Interrogate boundaries to confirm only valid variants remain
    # Expect 2 passed variations: The high-depth TP53 variant, and the bypassed Structural Variant
    assert len(report.variants) == 2, f"Pipeline Error: {report.qc_flags}"
    assert report.variants[0]["gene"] == "TP53"
    assert report.variants[1]["gene"] == "SV: INS"