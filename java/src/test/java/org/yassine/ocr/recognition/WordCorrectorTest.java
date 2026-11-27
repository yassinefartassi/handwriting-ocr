package org.yassine.ocr.recognition;

import com.fasterxml.jackson.annotation.JsonIgnoreProperties;
import org.junit.jupiter.api.Test;
import tools.jackson.databind.json.JsonMapper;

import java.io.File;
import java.util.List;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

class WordCorrectorTest {

    private static final String CHARSET =
            " !\"#&'()*+,-./0123456789:;?ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";

    @JsonIgnoreProperties(ignoreUnknown = true)
    record CtcCase(float[][] logProbs, List<String> words, List<Double> logProb) {}

    /** samples/ctc_cases.json: random tables scored by PyTorch's CTC loss (python/correction_samples.py). */
    @Test
    void ctcMatchesPyTorch() {
        CtcCase[] cases = JsonMapper.builder().build().readValue(new File("../samples/ctc_cases.json"), CtcCase[].class);
        int checked = 0;
        for (CtcCase c : cases) {
            for (int i = 0; i < c.words().size(); i++) {
                double java = WordCorrector.logLikelihood(c.logProbs(), 0, c.logProbs().length, labels(c.words().get(i)), 0);
                Double python = c.logProb().get(i);
                if (python == null) {
                    assertEquals(Double.NEGATIVE_INFINITY, java, c.words().get(i));   // word longer than the columns
                } else {
                    assertEquals(python, java, 1e-3 + 1e-5 * Math.abs(python), c.words().get(i));
                }
                checked++;
            }
        }
        assertEquals(125, checked);
    }

    @Test
    void ctcOfAShortExampleByHand() {
        // 2 columns, classes {blank, a}: P(a) = sum of the paths "aa", "a-", "-a"
        float pa = 0.6f, pb = 0.4f;
        float[][] lp = {{(float) Math.log(pb), (float) Math.log(pa)}, {(float) Math.log(pb), (float) Math.log(pa)}};
        double expected = Math.log(pa * pa + pa * pb + pb * pa);
        assertEquals(expected, WordCorrector.logLikelihood(lp, 0, 2, new int[]{1}, 0), 1e-6);
        // "aa" needs a blank between the two a's: impossible in 2 columns
        assertEquals(Double.NEGATIVE_INFINITY, WordCorrector.logLikelihood(lp, 0, 2, new int[]{1, 1}, 0));
    }

    @Test
    void findsDictionaryWordsWithinTwoEdits() {
        WordCorrector corrector = corrector(Map.of("think", 50, "thing", 40, "thin", 5, "chink", 3, "elephant", 2), 2);
        List<String> found = corrector.candidates("thinu");
        assertTrue(found.containsAll(List.of("think", "thing", "thin", "chink")), found.toString());
        assertTrue(!found.contains("elephant"));
        assertEquals(List.of("think"), corrector(Map.of("think", 1, "chink", 1), 1).candidates("thinu"));
    }

    @Test
    void editDistance() {
        assertEquals(0, WordCorrector.editDistance("abc", "abc"));
        assertEquals(1, WordCorrector.editDistance("thinu", "think"));
        assertEquals(1, WordCorrector.editDistance("chonges", "changes"));
        assertEquals(3, WordCorrector.editDistance("kitten", "sitting"));
    }

    @Test
    void keepsTheCaseOfTheWordAsRead() {
        assertEquals("think", WordCorrector.matchCase("think", "thinu"));
        assertEquals("Think", WordCorrector.matchCase("think", "Thinu"));
        assertEquals("THINK", WordCorrector.matchCase("think", "THINU"));
        assertEquals("A", WordCorrector.matchCase("a", "I"));    // a lone capital is a capital, not "all caps"
    }

    @Test
    void fixesAWordTheImageSupportsAndLeavesNumbersAndPunctuation() {
        // the model clearly saw "thin" + an unsure last letter (u 0.55 vs k 0.40), then " 42."
        WordCorrector corrector = corrector(Map.of("think", 100), 2);
        float[][] lp = columns("t", "h", "i", "n", "u:0.55,k:0.40", " ", "4", "2", ".");
        WordCorrector.Result result = corrector.correct(lp, lp.length);
        assertEquals("think 42.", result.text());
        assertEquals(List.of(new WordCorrector.Change("thinu", "think")), result.changes());
    }

    @Test
    void anUnknownWordTheImageClearlyShowsIsKept() {
        WordCorrector corrector = corrector(Map.of("think", 100), 2);
        float[][] lp = columns("T", "h", "i", "n", "x:0.999");
        assertEquals("Thinx", corrector.correct(lp, lp.length).text());
    }

    @Test
    void aWordWithACapitalAfterASmallLetterIsLeftAlone() {
        // '"My' misread as "wMy" must not become "my"/"try": the w is really a quote mark
        WordCorrector corrector = corrector(Map.of("my", 500, "try", 100), 2);
        float[][] lp = columns("w:0.5,\":0.45", "M", "y");
        assertEquals("wMy", corrector.correct(lp, lp.length).text());
    }

    // ------------------------------------------------------------------ helpers

    private static WordCorrector corrector(Map<String, Integer> lexicon, int maxDistance) {
        return new WordCorrector(CHARSET, 0, new WordCorrector.Settings(maxDistance, 6, 0.25, false), lexicon);
    }

    private static int[] labels(String word) {
        int[] l = new int[word.length()];
        for (int i = 0; i < word.length(); i++) {
            l[i] = CHARSET.indexOf(word.charAt(i)) + 1;
        }
        return l;
    }

    /** One column per spec, each followed by a blank column. "u:0.55,k:0.40" = those probabilities, rest spread. */
    private static float[][] columns(String... specs) {
        int classes = CHARSET.length() + 1;
        float[][] out = new float[specs.length * 2][];
        for (int i = 0; i < specs.length; i++) {
            double[] p = new double[classes];
            double used = 0;
            for (String part : specs[i].split(",")) {
                String[] kv = part.split(":");
                double prob = kv.length > 1 ? Double.parseDouble(kv[1]) : 0.99;
                p[CHARSET.indexOf(kv[0].charAt(0)) + 1] = prob;
                used += prob;
            }
            double rest = (1 - used) / classes;
            out[2 * i] = toLog(p, rest);
            double[] blank = new double[classes];
            blank[0] = 0.99;
            out[2 * i + 1] = toLog(blank, 0.01 / classes);
        }
        return out;
    }

    private static float[] toLog(double[] p, double rest) {
        float[] lp = new float[p.length];
        for (int k = 0; k < p.length; k++) {
            lp[k] = (float) Math.log(p[k] + rest);
        }
        return lp;
    }
}
