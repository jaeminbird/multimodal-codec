from codec.cli import main
from codec.render.preview import preview_html, write_preview


def test_preview_lists_selected_and_dropped_elements(synthetic_vcf):
    html = preview_html(synthetic_vcf.manifest, synthetic_vcf.load_image, 1500,
                        question="Q?", options=["A. x", "B. y"])
    assert html.startswith("<!doctype html>")
    assert "<img" in html and "data:image/jpeg;base64," in html
    assert "[00:" in html
    assert "Not selected" in html
    assert "Q?" in html


def test_write_preview_creates_the_file(synthetic_vcf, tmp_path):
    out_path = write_preview(synthetic_vcf.manifest, synthetic_vcf.load_image, 500,
                             tmp_path / "page.preview.html")
    assert out_path.exists()
    assert "keyframe" in out_path.read_text(encoding="utf-8")


def test_cli_preview(synthetic_vcf, tmp_path):
    out_path = tmp_path / "cli.preview.html"
    exit_code = main(["preview", str(synthetic_vcf.path), "--budget", "800",
                      "--out", str(out_path), "--rules", "text_only"])
    assert exit_code == 0
    html = out_path.read_text(encoding="utf-8")
    assert "<img" not in html
    assert "speech" in html


def test_cli_preview_accepts_every_bench_rule_preset(synthetic_vcf, tmp_path):
    from codec.baselines import RULE_PRESETS

    for name in RULE_PRESETS:
        out_path = tmp_path / f"{name}.preview.html"
        assert main(["preview", str(synthetic_vcf.path), "--budget", "800",
                     "--out", str(out_path), "--rules", name]) == 0
        assert out_path.exists()


def test_cli_preview_rejects_unknown_rules(synthetic_vcf, tmp_path):
    import pytest

    with pytest.raises(SystemExit):
        main(["preview", str(synthetic_vcf.path), "--budget", "800",
              "--out", str(tmp_path / "x.html"), "--rules", "nope"])
