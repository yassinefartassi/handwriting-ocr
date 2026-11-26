package org.yassine.ocr.recognition;

import org.junit.jupiter.api.Test;

import java.awt.Color;
import java.awt.Graphics2D;
import java.awt.image.BufferedImage;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;

class LinePreprocessorTest {

    private final LinePreprocessor preprocessor = new LinePreprocessor(64, 1600, 4, 128);

    private static BufferedImage blankLine(int width, int height) {
        BufferedImage image = new BufferedImage(width, height, BufferedImage.TYPE_BYTE_GRAY);
        Graphics2D g = image.createGraphics();
        g.setColor(Color.WHITE);
        g.fillRect(0, 0, width, height);
        g.dispose();
        return image;
    }

    @Test
    void resizesToHeight64KeepingTheAspectRatioAndPadsTheWidth() {
        LinePreprocessor.Input input = preprocessor.prepare(blankLine(1000, 128));   // -> 500 x 64

        assertArrayEquals(new long[]{1, 1, 64, 512}, input.shape());                 // 500 rounded up to 512
        assertEquals(500 / 4, input.outputSteps());                                  // only the real columns
    }

    @Test
    void veryLongLinesAreCappedAtMaxWidth() {
        LinePreprocessor.Input input = preprocessor.prepare(blankLine(10_000, 128));

        assertEquals(1664, input.shape()[3]);       // 1600 rounded up to a multiple of 128
        assertEquals(400, input.outputSteps());
    }

    @Test
    void whitePaperBecomesZeroAndBlackInkBecomesOne() {
        BufferedImage image = blankLine(256, 64);
        Graphics2D g = image.createGraphics();
        g.setColor(Color.BLACK);
        g.fillRect(0, 0, 128, 64);                   // left half ink
        g.dispose();

        float[] data = preprocessor.prepare(image).data();

        assertEquals(1f, data[10], 1e-6);            // ink
        assertEquals(0f, data[250], 1e-6);           // paper
    }

    @Test
    void colorImagesUsePillowsGrayFormula() {
        BufferedImage rgb = new BufferedImage(1, 1, BufferedImage.TYPE_INT_RGB);
        rgb.setRGB(0, 0, new Color(200, 100, 50).getRGB());

        // Pillow: L = R*299/1000 + G*587/1000 + B*114/1000 = 59.8 + 58.7 + 5.7 = 124.2 -> 124
        assertEquals(124, LinePreprocessor.toGray(rgb)[0]);
    }
}
