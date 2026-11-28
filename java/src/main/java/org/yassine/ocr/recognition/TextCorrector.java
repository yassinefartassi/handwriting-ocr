package org.yassine.ocr.recognition;

import java.util.List;

/**
 * Turns what the model read into the final text. Implementations get the model's raw output (per-column
 * log-probabilities), not just the text, so they can weigh how sure the model was about each letter.
 *
 * Today: {@link WordCorrector} (dictionary + CTC scoring). The interface leaves room for other strategies
 * later, such as an LLM-based corrector, without changing the rest of the app.
 */
public interface TextCorrector {

    record Change(String read, String corrected) {}

    record Result(String text, List<Change> changes) {}

    /** logProbs[t][k] for the first `steps` real columns of one line. */
    Result correct(float[][] logProbs, int steps);
}
