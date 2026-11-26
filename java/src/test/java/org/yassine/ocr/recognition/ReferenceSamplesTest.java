package org.yassine.ocr.recognition;

import com.fasterxml.jackson.annotation.JsonIgnoreProperties;
import org.junit.jupiter.api.AfterAll;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import tools.jackson.databind.json.JsonMapper;

import javax.imageio.ImageIO;
import java.io.File;
import java.util.List;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Java must read each reference line EXACTLY like Python did (samples/expected.json: "read" from export_onnx.py,
 * "corrected" from correction_samples.py).
 * This catches any preprocessing or decoding difference, which would otherwise only show as lower accuracy.
 */
class ReferenceSamplesTest {

    @JsonIgnoreProperties(ignoreUnknown = true)
    record Sample(String file, String truth, String read, String corrected) {}

    private static HandwritingModel model;

    @BeforeAll
    static void load() throws Exception {
        model = new HandwritingModel("../model");
    }

    @AfterAll
    static void close() throws Exception {
        model.close();
    }

    static List<Sample> samples() {
        return List.of(JsonMapper.builder().build().readValue(new File("../samples/expected.json"), Sample[].class));
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("samples")
    void javaReadsLikePython(Sample sample) throws Exception {
        Recognition result = model.readLine(ImageIO.read(new File("../samples/" + sample.file())));

        assertEquals(sample.read(), result.rawText());
        assertEquals(sample.corrected(), result.text());
        assertEquals(result.rawText().length(), result.characters().size());
        assertTrue(result.confidence() > 0.5 && result.confidence() <= 1.0);
    }
}
