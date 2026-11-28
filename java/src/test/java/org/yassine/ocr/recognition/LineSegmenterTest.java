package org.yassine.ocr.recognition;

import org.junit.jupiter.api.Test;

import java.awt.image.BufferedImage;
import java.util.List;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

class LineSegmenterTest {

    private static final List<String> SIX = List.of(
            "line_0.png", "line_1.png", "line_2.png", "line_3.png", "line_4.png", "line_5.png");

    private final LineSegmenter segmenter = new LineSegmenter();

    @Test
    void findsEveryLineOfATiltedUnevenlyLitPage() throws Exception {
        LineSegmenter.Result result = segmenter.segment(TestPages.page(SIX, 30, 3.0));

        assertEquals(6, result.lines().size());
        assertTrue(Math.abs(Math.abs(result.skewDegrees()) - 3.0) < 1.0, "skew " + result.skewDegrees());
        int previousTop = Integer.MIN_VALUE;
        for (LineSegmenter.Line line : result.lines()) {
            int top = line.corners().get(0).y();
            assertTrue(top > previousTop, "lines come top to bottom");
            previousTop = top;
            int height = line.image().getHeight();          // one line, not two glued together, not a sliver
            assertTrue(height > 25 && height < 2.2 * TestPages.LINE_HEIGHT, "line height " + height);
        }
    }

    @Test
    void separatesLinesThatAlmostTouch() throws Exception {
        assertEquals(6, segmenter.segment(TestPages.page(SIX, 5, -1.5)).lines().size());
    }

    @Test
    void notebookRulingIsNotTakenForLinesOfText() throws Exception {
        // ruling under every line of writing, on the empty rows above and below, plus a margin line
        LineSegmenter.Result result = segmenter.segment(TestPages.page(SIX, 30, 2.0, true));
        assertEquals(6, result.lines().size());
        for (LineSegmenter.Line line : result.lines()) {
            int height = line.image().getHeight();
            assertTrue(height < 2.2 * TestPages.LINE_HEIGHT, "line height " + height);
        }
    }

    @Test
    void aBlankPageHasNoLines() {
        BufferedImage blank = new BufferedImage(1200, 1600, BufferedImage.TYPE_INT_RGB);
        for (int y = 0; y < 1600; y++) {
            for (int x = 0; x < 1200; x++) {
                int v = 215 + (x * 7 + y * 13) % 11;          // paper texture, no ink
                blank.setRGB(x, y, (v << 16) | (v << 8) | v);
            }
        }
        assertEquals(0, segmenter.segment(blank).lines().size());
    }

    @Test
    void aPhotoOfJustOneLineIsOneLine() throws Exception {
        LineSegmenter.Result result = segmenter.segment(TestPages.line("line_1.png"));
        assertEquals(1, result.lines().size());
    }

    @Test
    void lineImagesAreWhiteAroundTheInk() throws Exception {
        for (LineSegmenter.Line line : segmenter.segment(TestPages.page(SIX, 30, 0)).lines()) {
            BufferedImage img = line.image();
            int[] corners = {img.getRaster().getSample(0, 0, 0), img.getRaster().getSample(img.getWidth() - 1, 0, 0),
                             img.getRaster().getSample(0, img.getHeight() - 1, 0)};
            for (int v : corners) assertEquals(255, v);
        }
    }
}
