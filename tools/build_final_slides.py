"""Eshaan's final-presentation slides, cloned from the team deck so formatting matches.

Keeps team slides 17 (Racing), 18 (Motif Library), 26-28 (RAG trio) and 30 (MAP-Elites
hypervolume layout) and rewrites them for the local racing and motif experiments.

    python tools/build_final_slides.py ~/Downloads/Final-Quantum-Optimization-Presentation.pptx
"""
import copy
import os
import sys

from pptx import Presentation
from pptx.dml.color import RGBColor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser(
    "~/Downloads/Final-Quantum-Optimization-Presentation.pptx")
OUT = os.path.join(ROOT, "slides", "eshaan_final_slides.pptx")
FIG = os.path.join(ROOT, "slides")

SLIDES = {
    17: {"text": {
        "Rectangle 140": ["Midterm pilot (Llama, 1 pair): hypervolume 26.35 vs 19.69 at 550 training runs",
                          "Final, 20 seed pairs: same final front as baseline, reached sooner, with 37–51% more circuits scored"]},
        "notes": "Eshaan: Every circuit's accuracy depends on its random starting angles: the same Iris circuit scored anywhere from 57% to 83% across 10 starts. So every child gets 10 trainings, which is expensive for obvious losers. Racing trains each child 3 times, then asks whether the noise, two standard errors either way, could change its Pareto rank. If yes, 3 more runs, up to 10. Only accuracy is raced; gate count is exact. At the midterm, a one-run pilot with Llama gave a better front for the same compute. For the final I ran 20 controlled seed pairs; the next slides show that test."},
    18: {"text": {
        "TextBox 139": ["Controlled test of the selection rules (10 seed pairs): 0.786 vs 0.808 hypervolume, no gain on its own. Next: Llama choosing motifs."]},
        "notes": "Eshaan: Each mutation prompt shows the LLM one block of one parent, so it never learns what worked elsewhere in the run. The motif library collects small code patterns that good circuits share and offers them in later prompts. Every two generations it collects blocks from Pareto-front circuits or edits that beat their parent, checks each still builds a valid circuit, has the LLM name it, offers up to three for the block being edited, and drops the ones that don't help. It stacks with MAP-Elites: the map picks parents, the library says which edits paid off. To isolate its selection rules from the LLM, I tested them in a controlled experiment; that's the last slide of my section."},
    26: {"text": {
        "Title 2": ["Baseline vs Racing: Hypothesis"],
        "TextBox 125": ["Question: does racing find a better Pareto front for the same training compute?"],
        "Rectangle 127": ["Racing's Pareto-front hypervolume after 3,000 training runs is no higher than the baseline's, when both start from the same generation 0."],
        "Rectangle 129": ["Racing's hypervolume after 3,000 training runs is higher.",
                          "Why: fewer trainings go to obvious losers, so the same compute scores more circuits."],
        "Rectangle 130": ["Decision rule: one-sided paired t-test on hypervolume after 3,000 training runs, final front re-scored on 10 fresh trainings, one pair per seed.",
                          "Reject H₀ if p < 0.05. Also checked with a one-sided Welch's t-test, the team's standard."],
        "TextBox 132": ["Two experiments, 10 seed pairs each: a small space (1,920 circuits) and a big one (~52 million). Random block edits replace the LLM, so only racing differs between arms."]},
        "notes": "Eshaan: This is my experiment, racing against the baseline. The question is whether racing finds a better Pareto front for the same training compute. Both arms start from the same generation 0 and stop after the same 3,000 training runs; the baseline trains every circuit 10 times, racing 3 to 10. The null is that racing's hypervolume is no higher. At the end every front is re-trained on 10 fresh starting points neither arm saw, so racing gets no credit for lucky three-training estimates. One-sided paired t-test, reject if p is below 0.05. To isolate racing from LLM noise and afford 10 seed pairs per space, mutations are random block edits instead of Llama calls; training, scoring and the racing code are the same as in the full pipeline. I ran it twice: a small space of about two thousand circuits, and a big one of about 52 million, where every layer has its own blocks."},
    27: {"text": {
        "Title 2": ["Baseline vs Racing: Hypervolume"],
        "Rectangle 126": ["5 / 10 · 7 / 10", "pairs won at the end, big · small space"],
        "Rectangle 127": ["p = 0.46 · 0.28", "final HV, paired t-test (Welch: 0.46 · 0.33)"],
        "Rectangle 128": ["9 / 10", "big-space pairs ahead at 1,000 runs"],
        "Rectangle 129": ["+37% · +51%", "circuits scored, same compute"]},
        "picture": os.path.join(FIG, "local_racing_two_spaces.png"),
        "notes": "Eshaan: Gold is the baseline, navy is racing; thick lines are the means of 10 seeds. The x-axis is training runs spent, so this is equal compute. In both spaces racing pulls ahead early: in the big space it leads in 9 of 10 pairs at 1,000 runs, because each circuit costs about 7 trainings instead of 10, so it scores 37 to 51% more circuits for the same compute. But the baseline catches up: at 3,000 runs racing won 5 of 10 pairs in the big space and 7 of 10 in the small one, and neither difference is significant, p = 0.46 and 0.28."},
    28: {"text": {
        "Title 2": ["Baseline vs Racing: Decision"],
        "Rectangle 125": ["Fail to reject H₀ in both spaces (paired p = 0.46, 0.28; Welch p = 0.46, 0.33): same final front, reached sooner."],
        "Rectangle 127": ["Gets there sooner: ahead at 1,000 runs in 9 of 10 big-space pairs (p = 0.003), at 500 runs in 8 of 10 small-space pairs (p = 0.014)",
                          "More circuits for the same compute: +37% and +51%, in every pair",
                          "Not fooled by noise: fronts held up when re-trained on 10 fresh starts",
                          "Every run beats the seed; racing matches its accuracy at 12 gates in 10 of 10 small-space runs vs 5 of 10 (p = 0.008)"],
        "Rectangle 129": ["Given enough runs, both arms end at the same front",
                          "Big-space 95% CI for the final gain: −0.023 to +0.025",
                          "Early checkpoints and the 12-gate check were picked after seeing the results (exploratory)",
                          "Next: racing with Llama, where every circuit also costs an LLM call (midterm pilot: 26.35 vs 19.69)"]},
        "notes": "Eshaan: So the decision: p is 0.46 and 0.28, so I fail to reject the null in both spaces. Racing doesn't end with a better front. What it does do, every time, is spend less compute per circuit: 37 to 51% more circuits for the same training runs, so it gets to a good front sooner, which matters when compute is the limit. Re-training on fresh starts shows it isn't fooled by its own noisy estimates. Following Dr. Zutty's feedback, I also checked against the seed: every run in every arm ends with a circuit that dominates the seed, and in the small space racing found a 12-gate circuit as accurate as the 28-gate seed in all 10 runs, against 5 of 10 for the baseline. Welch's t-test, the team's standard, gives the same verdict as the paired test: p of 0.46 and 0.33. One caution: I picked the early checkpoints after seeing the curves, so treat those as exploratory. The next step is racing with Llama in the loop, where every circuit also costs an LLM call, so the savings matter more; the midterm pilot there was 26.35 vs 19.69."},
    30: {"text": {
        "Title 2": ["Motif Library: Controlled Test"],
        "Rectangle 126": ["3 / 10", "pairs won vs baseline"],
        "Rectangle 127": ["0.808 vs 0.786", "Baseline vs motifs, re-scored HV"],
        "Rectangle 128": ["p = 0.92", "paired t-test (Welch: 0.94): no gain"],
        "Rectangle 129": ["96.7%, 22 gates", "best circuit of any arm (motif arms)"]},
        "picture": os.path.join(FIG, "local_motifs_four_arms.png"),
        "notes": "Eshaan: This experiment isolates the library's rules from the LLM: the same collection, evidence weights, crediting and pruning as the real code, with the LLM's choice replaced by a coin flip, so an edit takes an offered motif half the time. Big space, 10 seeds, same budget. The library didn't help: 0.786 vs 0.808 hypervolume, it won 3 of 10 pairs, and adding it to racing didn't help either. Looking inside, every library ended up recommending one-layer circuits, so copying motifs blindly pulled the search toward small circuits and it explored less. It did find the best circuit of any arm, 96.7% at 22 gates. The takeaway: the selection rules alone aren't enough; whether the library helps depends on the LLM using motifs selectively, which is the next experiment."},
}
# Slide 40's table is the style template for the comparison with the team's features.
SLIDES[40] = {
    "text": {"Title 2": ["Racing and Motifs vs the Team's Features"],
             "TextBox 127": ["Team rows: Llama runs, hypervolume at generation 34. Gold rows: controlled random-edit runs at 3,000 training runs. Gold-row p: one-sided Welch. Compare verdicts, not raw hypervolume."]},
    "table": {
        "widths": [2.25, 0.6, 2.05, 1.55, 2.65],
        "rows": [
            ["Feature", "Pairs", "Final HV: baseline → feature", "Result", "What else changed"],
            ["RAG only", "3", "0.71 → 0.85, won 3 of 3", "p = 0.009, significant", "60% of circuits valid vs 28%"],
            ["All-on (ASCII + RAG + MAP-Elites + dedup)", "8", "0.741 → 0.827, won 8 of 8", "p = 0.0001, significant", "39% of circuits work vs 23%"],
            ["ASCII only", "11", "0.723 → 0.713, won 7 of 11", "p = 0.68, no gain", "No more deleted qubits"],
            ["MAP-Elites + dedup", "3", "0.739 → 0.741, won 1 of 3", "p = 0.60, no gain", "Repeat circuits 44% → 16%"],
            ["Racing, small space", "10", "0.745 → 0.748, won 7 of 10", "p = 0.33, no gain", "+51% circuits, same compute"],
            ["Racing, big space", "10", "0.808 → 0.809, won 5 of 10", "p = 0.46, no gain", "+37% circuits; ahead at 1,000 runs in 9 of 10"],
            ["Motif library (selection rules)", "10", "0.808 → 0.786, won 3 of 10", "p = 0.94, no gain", "Best circuit of any arm: 96.7%, 22 gates"],
        ],
        "mine": {5, 6, 7},
        "significant": {1, 2},
    },
    "notes": "Eshaan: Here's how my results line up with the rest of the team's. Two things beat the baseline significantly: RAG, because it fixes the biggest failure, circuits crashing on made-up Qiskit functions, and the all-on run that stacks RAG with ASCII and MAP-Elites. The features that change the search itself, ASCII, MAP-Elites, racing and the motif rules, each fail to reject on their own, but each does something measurable: no deleted qubits, fewer repeats, and for racing 37 to 51% more circuits scored for the same compute. My racing tests have 10 pairs per space, more than most single-feature tests, and re-score the fronts on fresh trainings. One caution: the team's rows are Llama runs and mine are controlled random-edit runs, so compare the verdicts, not the raw numbers. Racing makes every circuit cheaper to score, which is complementary to RAG and ASCII making every circuit more likely to work, so the next experiment is racing added to the all-on run."}
KEEP = [17, 18, 26, 27, 28, 30, 40]


def build_table(slide, spec):
    """Replace the template table with one in the same style (navy header, gray first column)."""
    from pptx.util import Inches, Pt
    old = next(sh for sh in slide.shapes if sh.has_table)
    left, top = old.left, old.top
    old._element.getparent().remove(old._element)
    rows, widths = spec["rows"], spec["widths"]
    row_h = 0.40
    frame = slide.shapes.add_table(len(rows), len(widths), left, top,
                                   Inches(sum(widths)), Inches(row_h * len(rows)))
    table = frame.table
    table.first_row = True
    table.horz_banding = False
    for i, w in enumerate(widths):
        table.columns[i].width = Inches(w)
    navy, gold, gray, white = (RGBColor(0x00, 0x30, 0x57), RGBColor(0xB3, 0xA3, 0x69),
                               RGBColor(0xD6, 0xDB, 0xD4), RGBColor(0xFF, 0xFF, 0xFF))
    for r, row in enumerate(rows):
        table.rows[r].height = Inches(row_h)
        for c, text in enumerate(row):
            cell = table.cell(r, c)
            cell.margin_left = cell.margin_right = Inches(0.06)
            cell.margin_top = cell.margin_bottom = Inches(0.03)
            cell.fill.solid()
            if r == 0:
                cell.fill.fore_color.rgb = navy
            elif c == 0:
                cell.fill.fore_color.rgb = gold if r in spec["mine"] else gray
            else:
                cell.fill.fore_color.rgb = white
            tf = cell.text_frame
            tf.word_wrap = True
            tf.text = text
            font = tf.paragraphs[0].runs[0].font
            font.name, font.size = "Roboto", Pt(10)
            font.bold = r == 0 or c == 0 or (c == 3 and r in spec["significant"])
            font.color.rgb = white if r == 0 else (navy if c == 3 and r in spec["significant"] else RGBColor(0, 0, 0))
            from pptx.enum.text import MSO_ANCHOR
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE


def set_text(shape, paragraphs):
    """Replace a shape's text, keeping each paragraph's first-run formatting."""
    tf = shape.text_frame
    ps = list(tf.paragraphs)
    for i, text in enumerate(paragraphs):
        if i < len(ps):
            p = ps[i]
        else:
            tf._txBody.append(copy.deepcopy(ps[-1]._p))
            p = tf.paragraphs[-1]
        if not p.runs:
            p.add_run()
        p.runs[0].text = text
        for r in p.runs[1:]:
            r._r.getparent().remove(r._r)
    for p in list(tf.paragraphs)[len(paragraphs):]:
        p._p.getparent().remove(p._p)


def main():
    prs = Presentation(SRC)
    ids = prs.slides._sldIdLst
    for i, sid in reversed(list(enumerate(list(ids), 1))):
        if i not in KEEP:
            prs.part.drop_rel(sid.rId)
            ids.remove(sid)
    for slide, num in zip(prs.slides, KEEP):
        spec = SLIDES[num]
        for sh in list(slide.shapes):
            if sh.name in spec["text"]:
                set_text(sh, spec["text"][sh.name])
            if sh.shape_type == 13 and "picture" in spec:
                left, top, w, h = sh.left, sh.top, sh.width, sh.height
                sh._element.getparent().remove(sh._element)
                pic = slide.shapes.add_picture(spec["picture"], left, top, width=w)
                if pic.height > h:
                    ratio = h / pic.height
                    pic.height, pic.width = h, int(pic.width * ratio)
        if "table" in spec:
            build_table(slide, spec["table"])
        slide.notes_slide.notes_text_frame.text = spec["notes"]
        if num == 17:   # second Results paragraph was a gold italic placeholder; match the first
            box = next(sh for sh in slide.shapes if sh.name == "Rectangle 140")
            first = box.text_frame.paragraphs[0].runs[0].font
            for r in box.text_frame.paragraphs[1].runs:
                r.font.italic = False
                r.font.color.rgb = RGBColor(0, 0, 0)
                r.font.size = first.size
    prs.save(OUT)
    print("saved", OUT)


if __name__ == "__main__":
    main()
