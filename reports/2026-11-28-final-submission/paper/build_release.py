"""Generate both submission PDFs without overwriting the archived final files."""
from format_apmcm_q3 import main as event_paper, ai_disclosure
from paper_figures_final import main as figure_paper
from trim_submission_appendix import main as compact_paper


if __name__ == "__main__":
    event_paper()
    ai_disclosure()
    figure_paper()
    compact_paper()
