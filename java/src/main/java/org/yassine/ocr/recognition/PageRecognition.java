package org.yassine.ocr.recognition;

import java.util.List;

/**
 * The result for a whole page.
 * text : every line's text, top to bottom, joined with newlines
 * lines: each line's outline in the uploaded photo (4 corners, clockwise from top-left) and its full result
 */
public record PageRecognition(
        String text,
        List<Line> lines,
        double skewDegrees,
        long segmentMs,
        long totalMs
) {
    public record Line(List<LineSegmenter.Point> corners, Recognition recognition) {}
}
