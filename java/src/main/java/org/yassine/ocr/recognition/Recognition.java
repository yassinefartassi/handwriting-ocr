package org.yassine.ocr.recognition;

import java.util.List;

/**
 * The result for one line.
 * text      : the final text (after dictionary correction, if enabled)
 * rawText   : what the model read, letter by letter, before correction
 * characters: every character of rawText with its confidence (0..1), so a UI can highlight doubtful letters
 * changes   : the words the dictionary replaced (read -> corrected)
 */
public record Recognition(
        String text,
        String rawText,
        double confidence,
        List<Character> characters,
        List<WordCorrector.Change> changes,
        long preprocessMs,
        long inferenceMs,
        long correctionMs
) {
    public record Character(String value, double confidence) {}
}
