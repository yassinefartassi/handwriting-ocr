package org.yassine.ocr.recognition;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;

class CtcDecoderTest {

    private final CtcDecoder decoder = new CtcDecoder("ehlo", 0);   // index 1=e, 2=h, 3=l, 4=o; 0 = blank

    /** One column per symbol, with that symbol very likely. */
    private static float[][] columns(int... best) {
        float[][] logProbs = new float[best.length][5];
        for (int t = 0; t < best.length; t++) {
            for (int k = 0; k < 5; k++) {
                logProbs[t][k] = (float) Math.log(k == best[t] ? 0.9 : 0.025);
            }
        }
        return logProbs;
    }

    @Test
    void mergesRepeatsAndDropsBlanks() {
        // h h - e - l l - l l - o o  ->  hello
        float[][] logProbs = columns(2, 2, 0, 1, 0, 3, 3, 0, 3, 3, 0, 4, 4);
        assertEquals("hello", decoder.decode(logProbs, logProbs.length).text());
    }

    @Test
    void aBlankIsNeededBetweenDoubleLetters() {
        // l l l without a blank is ONE l
        assertEquals("l", decoder.decode(columns(3, 3, 3), 3).text());
    }

    @Test
    void ignoresPaddingColumnsAfterTheRealOnes() {
        float[][] logProbs = columns(2, 0, 4, 3, 3, 3);      // the last 3 columns are padding
        assertEquals("ho", decoder.decode(logProbs, 3).text());
    }

    @Test
    void reportsOneConfidencePerCharacter() {
        CtcDecoder.Decoded decoded = decoder.decode(columns(2, 0, 4), 3);
        assertEquals(2, decoded.confidences().size());
        assertEquals(0.9, decoded.confidences().get(0), 1e-6);
    }
}
