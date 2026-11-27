package org.yassine.ocr.recognition;

import ai.onnxruntime.OrtException;
import org.springframework.http.HttpStatus;
import org.springframework.http.MediaType;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.PostMapping;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RequestParam;
import org.springframework.web.bind.annotation.RestController;
import org.springframework.web.multipart.MultipartFile;
import org.springframework.web.server.ResponseStatusException;

import javax.imageio.ImageIO;
import java.awt.image.BufferedImage;
import java.io.IOException;
import java.util.Map;

@RestController
@RequestMapping("/api")
public class RecognitionController {

    private final HandwritingModel model;

    public RecognitionController(HandwritingModel model) {
        this.model = model;
    }

    /** One image containing ONE line of handwriting -> text. */
    @PostMapping(value = "/recognize/line", consumes = MediaType.MULTIPART_FORM_DATA_VALUE)
    public Recognition recognizeLine(@RequestParam("image") MultipartFile file) throws IOException, OrtException {
        return model.readLine(readImage(file));
    }

    /** A photo of a handwritten page (one column of lines) -> its lines, each read, top to bottom. */
    @PostMapping(value = "/recognize/page", consumes = MediaType.MULTIPART_FORM_DATA_VALUE)
    public PageRecognition recognizePage(@RequestParam("image") MultipartFile file) throws IOException, OrtException {
        return model.readPage(readImage(file));
    }

    @GetMapping("/model")
    public Map<String, Object> modelInfo() {
        ModelInfo info = model.info();
        return Map.of("characters", info.charset(), "inputHeight", info.height(), "maxWidth", info.maxWidth(),
                "dictionaryCorrection", info.correction() == null ? "off" : info.correction());
    }

    static BufferedImage readImage(MultipartFile file) throws IOException {
        if (file.isEmpty()) {
            throw new ResponseStatusException(HttpStatus.BAD_REQUEST, "No image uploaded");
        }
        BufferedImage image = ImageIO.read(file.getInputStream());
        if (image == null) {
            throw new ResponseStatusException(HttpStatus.BAD_REQUEST, "Not a supported image (use PNG or JPG)");
        }
        return image;
    }
}
