package org.yassine.ocr.recognition;

import java.util.ArrayList;
import java.util.List;

/**
 * CTC greedy ("best path") decoding: most likely symbol per column, merge repeats, drop blanks.
 *   columns:  h h - e - l l - l l - o o
 *   result :  h   e   l     l     o        -> "hello"
 * Also returns a confidence per character (its probability in the column where it starts).
 */
public final class CtcDecoder {

    public record Decoded(String text, List<Double> confidences) {}

    private final String charset;
    private final int blank;

    public CtcDecoder(String charset, int blank) {
        this.charset = charset;
        this.blank = blank;
    }

    /** logProbs[t][k] = log-probability of symbol k at column t (only the first `steps` columns are real). */
    public Decoded decode(float[][] logProbs, int steps) {
        StringBuilder text = new StringBuilder();
        List<Double> confidences = new ArrayList<>();
        int previous = blank;
        for (int t = 0; t < Math.min(steps, logProbs.length); t++) {
            int best = argmax(logProbs[t]);
            if (best != previous && best != blank) {
                text.append(charset.charAt(best - 1));             // index 1 = first character
                confidences.add(Math.exp(logProbs[t][best]));
            }
            previous = best;
        }
        return new Decoded(text.toString(), confidences);
    }

    static int argmax(float[] values) {
        int best = 0;
        for (int i = 1; i < values.length; i++) {
            if (values[i] > values[best]) {
                best = i;
            }
        }
        return best;
    }
}
