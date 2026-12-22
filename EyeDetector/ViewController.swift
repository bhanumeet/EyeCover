import UIKit
import AVFoundation
import Vision
import CoreML
import Accelerate
import Darwin
import Photos
import ImageIO
import UniformTypeIdentifiers
import os
import AVKit

// MARK: - Debug logging (filter Xcode console by "EyeDetectorDBG")
private enum EyeDetectorDebug {
    static let enabled = true
    private static let logger = Logger(subsystem: "com.eyedetector.debug", category: "EyeDetectorDBG")

    static func log(_ message: String, category: String = "GENERAL") {
        guard enabled else { return }
        let ts = String(format: "%.3f", CFAbsoluteTimeGetCurrent())
        let line = "[\(ts)][EyeDetectorDBG][\(category)] \(message)"
        print(line)
        logger.debug("\(line, privacy: .public)")
    }

    static func dumpMetadata(_ metadata: [String: Any], label: String) {
        log("===== METADATA DUMP START: \(label) =====", category: "META")
        log("Top-level keys (\(metadata.count)): \(Array(metadata.keys).sorted())", category: "META")
        for key in metadata.keys.sorted() {
            summarizeValue(metadata[key], path: key, depth: 0)
        }
        let tiff = metadata[kCGImagePropertyTIFFDictionary as String] as? [String: Any]
            ?? (metadata[kCGImagePropertyTIFFDictionary as String] as? NSDictionary) as? [String: Any]
        let make = tiff?[kCGImagePropertyTIFFMake as String]
        let model = tiff?[kCGImagePropertyTIFFModel as String]
        log("TIFF Make=\(String(describing: make)) Model=\(String(describing: model))", category: "META")
        log("===== METADATA DUMP END: \(label) =====", category: "META")
    }

    private static func summarizeValue(_ value: Any?, path: String, depth: Int) {
        guard depth < 3 else {
            log("\(path) = <max depth>", category: "META")
            return
        }
        switch value {
        case let dict as [String: Any]:
            log("\(path) = Dictionary(\(dict.count) keys): \(Array(dict.keys).sorted())", category: "META")
            for key in dict.keys.sorted() {
                summarizeValue(dict[key], path: "\(path).\(key)", depth: depth + 1)
            }
        case let dict as NSDictionary:
            log("\(path) = NSDictionary(\(dict.count) keys)", category: "META")
            for key in dict.allKeys {
                summarizeValue(dict[key], path: "\(path).\(key)", depth: depth + 1)
            }
        case let arr as [Any]:
            log("\(path) = Array(\(arr.count))", category: "META")
        case let data as Data:
            log("\(path) = Data(\(data.count) bytes)", category: "META")
        case let str as String:
            log("\(path) = \"\(str)\"", category: "META")
        case let num as NSNumber:
            log("\(path) = \(num)", category: "META")
        case .none:
            log("\(path) = nil", category: "META")
        default:
            if let value {
                log("\(path) = \(String(describing: value)) [type=\(type(of: value))]", category: "META")
            } else {
                log("\(path) = nil", category: "META")
            }
        }
    }

    static func metadataFromJPEGData(_ data: Data, label: String) {
        guard let source = CGImageSourceCreateWithData(data as CFData, nil) else {
            log("FAILED to create CGImageSource for \(label)", category: "META")
            return
        }
        let props = CGImageSourceCopyPropertiesAtIndex(source, 0, nil) as? [String: Any] ?? [:]
        dumpMetadata(props, label: label)
        let uti = CGImageSourceGetType(source) as String? ?? "unknown"
        log("JPEG source UTI=\(uti) byteCount=\(data.count)", category: "META")
    }
}

class ViewController: UIViewController, AVCaptureVideoDataOutputSampleBufferDelegate, AVCapturePhotoCaptureDelegate, AVCaptureFileOutputRecordingDelegate, UITextFieldDelegate {
    
    // MARK: - Properties
    var captureSession: AVCaptureSession!
    var previewLayer: AVCaptureVideoPreviewLayer!
    var detectionLayer: CALayer!
    var faceDetectionRequest: VNRequest!
    var eyeDetectionRequest: VNCoreMLRequest?
    var flashView: UIView!
    var captureButton: UIButton!
    var switchCameraButton: UIButton!
    var retakeButton: UIButton!
    var saveButton: UIButton!
    var capturedImageView: UIImageView!
    var isFlashOn = false
    var photoOutput: AVCapturePhotoOutput!
    var capturedImage: UIImage?
    /// Overlaid JPEG bytes with original camera EXIF / TIFF / MakerApple metadata preserved.
    var capturedImageDataWithMetadata: Data?
    var currentCameraPosition: AVCaptureDevice.Position = .front
    var faceOverlayView: FaceOverlayView!
    var isCapturingImage = false
    /// Prevents saving the same captured photo more than once.
    var hasSavedCurrentPhoto = false
    var captureModeLabel: UILabel!
    var textField: UITextField!
    var radioButtonGroup: UISegmentedControl!
    /// Photo vs Video capture mode (LC/RC/AC remain for labeling).
    var mediaModeControl: UISegmentedControl!
    var originalTextFieldFrame: CGRect!
    var recordedBoundingBoxes: [CGRect] = []
    var captureResult: String = ""
    var result: String = ""
    
    // Labels for real-time display
    var captureResultLabel: UILabel!
    var distanceLabel: UILabel!  // Label to display proximity info
    
    // Live eye counter labels
    var leftEyeCountLabel: UILabel!
    var rightEyeCountLabel: UILabel!
    
    // Flag to start counting eyes only after the camera button is pressed.
    var shouldCountEyes: Bool = false
    
    let maxFrames = 100
    var frameCount = 0
    var consecutiveOneEyeFrames: Int = 0
    var oneEyeDetectionWindow: [Bool] = []
    let windowSize = 10
    
    // One-eye counters:
    var oneEyeLeftCount: Int = 0   // corresponds to events where detected eye was "left" → result should be "LC"
    var oneEyeRightCount: Int = 0  // corresponds to events where detected eye was "right" → result should be "RC"
    var lastCoveredUncoveredEye: String?
    
    // Store the original screen brightness.
    var originalBrightness: CGFloat = UIScreen.main.brightness

    // Debug / perf instrumentation
    private var debugFrameIndex: Int = 0
    private var debugIsProcessingFrame: Bool = false
    private var debugDroppedFrames: Int = 0
    private var debugLastPerfLogTime: CFAbsoluteTime = 0
    private var debugVisionMsSum: Double = 0
    private var debugVisionSampleCount: Int = 0
    private var debugUIUpdateMsSum: Double = 0
    private var debugUIUpdateSampleCount: Int = 0
    private var debugLastSavedLocalIdentifier: String?

    // MARK: - Video mode (AVCaptureMovieFileOutput + 15/15 trim)
    private struct VideoOverlaySnapshot {
        let actionText: String
        let patientName: String
        let deviceName: String
        let triggerTimeInClip: CMTime
        let clipDuration: CMTime
    }
    
    /// Real EXIF tags from one still captured in the same session as the video (not invented).
    private struct VideoPhotoEXIFSnapshot {
        let lensModel: String?
        let lensMake: String?
        let focalLengthMm: String?
        /// 35mm-equivalent from the still (includes digital zoom if any).
        let focalLength35mm: String?
        /// EXIF DigitalZoomRatio from the still (1.0 = none).
        let digitalZoomRatio: Double?
        let fNumber: String?
        let iso: String?
        let tiffMake: String?
        let tiffModel: String?
    }
    
    private let videoPreTriggerFrameCount = 15
    private let videoPostTriggerFrameCount = 30
    private let videoTargetFPS: Double = 30
    private let videoTargetWidth: Int32 = 3840
    private let videoTargetHeight: Int32 = 2160
    /// 15 frames @ 30fps
    private var videoPreRollDuration: CMTime {
        CMTime(value: CMTimeValue(videoPreTriggerFrameCount), timescale: CMTimeScale(videoTargetFPS))
    }
    private var videoPostRollDuration: CMTime {
        CMTime(value: CMTimeValue(videoPostTriggerFrameCount), timescale: CMTimeScale(videoTargetFPS))
    }
    
    private var movieFileOutput: AVCaptureMovieFileOutput!
    private var movieRecordingURL: URL?
    /// Capture-clock PTS corresponding to movie timeline t=0 (first written frame).
    private var movieCaptureOriginPTS: CMTime = .invalid
    /// Movie-timeline time (relative to recording start) of the both-eyes frame.
    private var movieTriggerTime: CMTime?
    private var movieStopAtTime: CMTime?
    private var movieCancelOnStop = false
    private var videoOverlaySnapshot: VideoOverlaySnapshot?
    /// Wall-clock anchors for VIDEO TIMING debug (filter console by "TIMING").
    private var movieRecordWallStart: CFAbsoluteTime = 0
    private var movieTriggerWallTime: CFAbsoluteTime = 0
    private var movieStopRequestWallTime: CFAbsoluteTime = 0
    private var movieOriginWallTime: CFAbsoluteTime = 0
    private var videoTimingLogCounter = 0
    private var videoTimingLastLogWall: CFAbsoluteTime = 0
    /// Real camera/lens tags harvested from one still (same session as the movie).
    private var videoPhotoEXIF: VideoPhotoEXIFSnapshot?
    /// When true, the next photo callback only fills `videoPhotoEXIF` (no UI / no save).
    private var isHarvestingVideoCameraEXIF = false
    /// Arm movie recording after the silent EXIF still finishes.
    private var pendingStartMovieAfterEXIF = false
    private var capturedVideoURL: URL?
    private var videoPreviewPlayer: AVPlayer?
    private var videoPreviewLayer: AVPlayerLayer?
    /// Circle stroke loader while a video clip is being captured (ImageGeneratingView-style).
    private var videoRecordingIndicator: UIView!
    private var videoLoaderTrackLayer: CAShapeLayer!
    private var videoLoaderProgressLayer: CAShapeLayer!
    /// Photo = system flash. Quick = torch/screen light, no pre-flash. Video = movie clip.
    private enum CaptureMediaMode: Int {
        case photo = 0
        case quick = 1
        case video = 2
    }
    /// Cached so the capture queue never reads `UISegmentedControl` off the main thread.
    private var mediaModeCached: CaptureMediaMode = .quick
    
    /// Photo mode is kept in code but hidden from the UI. The control only shows Quick | Video.
    private static let visibleMediaModes: [CaptureMediaMode] = [.quick, .video]
    
    private func mediaModeFromControl() -> CaptureMediaMode {
        let index = mediaModeControl?.selectedSegmentIndex ?? 0
        guard index >= 0, index < Self.visibleMediaModes.count else { return .quick }
        return Self.visibleMediaModes[index]
    }
    
    private var mediaMode: CaptureMediaMode {
        if Thread.isMainThread {
            return mediaModeFromControl()
        }
        return mediaModeCached
    }
    
    private var isVideoMode: Bool { mediaMode == .video }
    private var isQuickMode: Bool { mediaMode == .quick }
    /// Video clips and Quick (frame-from-buffer) both run the camera at 4K/30.
    private var uses4KLiveFrames: Bool { mediaMode == .video || mediaMode == .quick }
    /// Reused to turn a live camera buffer into a CGImage for Quick mode.
    private let quickFrameContext = CIContext()
    private func syncVideoModeCache() {
        mediaModeCached = mediaModeFromControl()
    }
    
    // MARK: - Lifecycle
    override func viewDidLoad() {
        super.viewDidLoad()
        logDeviceDiagnostics()
        
        setupCamera()
        setupLayers()
        setupModel()
        setupCaptureButton()
        setupSwitchCameraButton()
        setupCapturedImageView()
        setupRetakeButton()
        setupSaveButton()
        setupFaceDetection()
        setupFaceOverlay()
        setupCaptureModeLabel()
        setupTextField()
        setupMediaModeControl()
        setupRadioButtons()
        setupVideoRecordingIndicator()
        setupDistanceLabel()  // Setup label to show proximity info
        setupEyeCountLabels() // Setup live left/right eye counter labels
        
        bringButtonsToFront()
        
        NotificationCenter.default.addObserver(self, selector: #selector(keyboardWillShow), name: UIResponder.keyboardWillShowNotification, object: nil)
        NotificationCenter.default.addObserver(self, selector: #selector(keyboardWillHide), name: UIResponder.keyboardWillHideNotification, object: nil)
        EyeDetectorDebug.log("viewDidLoad complete — starting capture session", category: "LIFECYCLE")
        // Start camera only after face request + UI are ready (prevents Thread-N IUO crash).
        DispatchQueue.global(qos: .userInitiated).async {
            self.captureSession.startRunning()
            EyeDetectorDebug.log("captureSession.startRunning finished isRunning=\(self.captureSession.isRunning)", category: "CAMERA")
        }
    }

    private func logDeviceDiagnostics() {
        let id = currentDeviceIdentifier()
        let name = currentDeviceModelName()
        let mapped = (name != id)
        EyeDetectorDebug.log("===== DEVICE DIAGNOSTICS =====", category: "DEVICE")
        EyeDetectorDebug.log("uname.machine / identifier = \(id)", category: "DEVICE")
        EyeDetectorDebug.log("mapped marketing name = \(name) (mapped=\(mapped))", category: "DEVICE")
        EyeDetectorDebug.log("UIDevice.model = \(UIDevice.current.model)", category: "DEVICE")
        EyeDetectorDebug.log("UIDevice.name = \(UIDevice.current.name)", category: "DEVICE")
        EyeDetectorDebug.log("UIDevice.systemName = \(UIDevice.current.systemName)", category: "DEVICE")
        EyeDetectorDebug.log("UIDevice.systemVersion = \(UIDevice.current.systemVersion)", category: "DEVICE")
        EyeDetectorDebug.log("ProcessInfo.processorCount = \(ProcessInfo.processInfo.processorCount)", category: "DEVICE")
        EyeDetectorDebug.log("ProcessInfo.physicalMemory = \(ProcessInfo.processInfo.physicalMemory)", category: "DEVICE")
        if #available(iOS 11.0, *) {
            EyeDetectorDebug.log("thermalState = \(ProcessInfo.processInfo.thermalState.rawValue) (0=nominal,1=fair,2=serious,3=critical)", category: "PERF")
        }
        EyeDetectorDebug.log("screen bounds=\(UIScreen.main.bounds) scale=\(UIScreen.main.scale) native=\(UIScreen.main.nativeBounds)", category: "DEVICE")
        EyeDetectorDebug.log("SIMULATOR_MODEL_IDENTIFIER=\(ProcessInfo.processInfo.environment["SIMULATOR_MODEL_IDENTIFIER"] ?? "nil")", category: "DEVICE")
        EyeDetectorDebug.log("===== END DEVICE DIAGNOSTICS =====", category: "DEVICE")
    }
    
    deinit {
        NotificationCenter.default.removeObserver(self)
    }
    
    // MARK: - Setup Methods
    private func bringButtonsToFront() {
        view.bringSubviewToFront(captureButton)
        view.bringSubviewToFront(switchCameraButton)
        view.bringSubviewToFront(retakeButton)
        view.bringSubviewToFront(saveButton)
        view.bringSubviewToFront(captureModeLabel)
        view.bringSubviewToFront(textField)
        view.bringSubviewToFront(mediaModeControl)
        view.bringSubviewToFront(radioButtonGroup)
        view.bringSubviewToFront(videoRecordingIndicator)
        view.bringSubviewToFront(leftEyeCountLabel)
        view.bringSubviewToFront(rightEyeCountLabel)
    }
    
    private func setupFaceOverlay() {
        faceOverlayView = FaceOverlayView(frame: view.bounds)
        view.addSubview(faceOverlayView)
    }
    
    private func setupCamera() {
        captureSession = AVCaptureSession()
        captureSession.sessionPreset = .high
        
        photoOutput = AVCapturePhotoOutput()
        photoOutput.isHighResolutionCaptureEnabled = true
        photoOutput.maxPhotoQualityPrioritization = .quality
        
        movieFileOutput = AVCaptureMovieFileOutput()
        
        configureCamera(for: currentCameraPosition)
        
        previewLayer = AVCaptureVideoPreviewLayer(session: captureSession)
        previewLayer.videoGravity = .resizeAspectFill
        previewLayer.frame = view.layer.bounds
        if let connection = previewLayer.connection {
            connection.automaticallyAdjustsVideoMirroring = false
            connection.isVideoMirrored = (currentCameraPosition == .front)
        }
        view.layer.addSublayer(previewLayer)
        
        EyeDetectorDebug.log("captureSession.preset=\(captureSession.sessionPreset.rawValue) highResPhoto=\(photoOutput.isHighResolutionCaptureEnabled) movieOutput=\(captureSession.outputs.contains(where: { $0 is AVCaptureMovieFileOutput }))", category: "CAMERA")
        // Session is started after full setup in viewDidLoad (avoids nil IUO crash on video thread).
    }
    
    private func configureCamera(for position: AVCaptureDevice.Position) {
        if movieFileOutput?.isRecording == true {
            movieCancelOnStop = true
            movieFileOutput.stopRecording()
        }
        
        captureSession.beginConfiguration()
        if let currentInput = captureSession.inputs.first {
            captureSession.removeInput(currentInput)
        }
        guard let camera = AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: position) else {
            print("\(position == .front ? "Front" : "Back") camera not available")
            captureSession.commitConfiguration()
            return
        }
        do {
            let input = try AVCaptureDeviceInput(device: camera)
            captureSession.addInput(input)
            if uses4KLiveFrames {
                captureSession.sessionPreset = .inputPriority
                applyMaxResolution30FPS(on: camera)
            } else {
                captureSession.sessionPreset = .high
                try camera.lockForConfiguration()
                let maxZoom = camera.activeFormat.videoMaxZoomFactor
                camera.videoZoomFactor = min(1.5, maxZoom)
                camera.unlockForConfiguration()
            }
            let formats = camera.formats.count
            let active = camera.activeFormat
            let dims = CMVideoFormatDescriptionGetDimensions(active.formatDescription)
            EyeDetectorDebug.log(
                "camera position=\(position.rawValue) videoMode=\(isVideoMode) zoom=\(camera.videoZoomFactor) formats=\(formats) activeDims=\(dims.width)x\(dims.height) maxFPS=\(active.videoSupportedFrameRateRanges.map { $0.maxFrameRate }) preset=\(captureSession.sessionPreset.rawValue)",
                category: "CAMERA"
            )
        } catch {
            print("Error setting up camera input: \(error)")
            EyeDetectorDebug.log("camera input error: \(error)", category: "CAMERA")
            captureSession.commitConfiguration()
            return
        }
        
        let videoOutput = AVCaptureVideoDataOutput()
        videoOutput.videoSettings = [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA]
        videoOutput.alwaysDiscardsLateVideoFrames = true
        videoOutput.setSampleBufferDelegate(self, queue: DispatchQueue(label: "videoQueue"))
        EyeDetectorDebug.log("videoOutput.alwaysDiscardsLateVideoFrames=true", category: "PERF")
        if let existingOutput = captureSession.outputs.first(where: { $0 is AVCaptureVideoDataOutput }) {
            captureSession.removeOutput(existingOutput)
        }
        captureSession.addOutput(videoOutput)
        
        if let photoOutput, !captureSession.outputs.contains(photoOutput), captureSession.canAddOutput(photoOutput) {
            captureSession.addOutput(photoOutput)
        }
        if let movieFileOutput, !captureSession.outputs.contains(movieFileOutput), captureSession.canAddOutput(movieFileOutput) {
            captureSession.addOutput(movieFileOutput)
        }
        
        if let movieConnection = movieFileOutput?.connection(with: .video) {
            if movieConnection.isVideoMirroringSupported {
                movieConnection.automaticallyAdjustsVideoMirroring = false
                movieConnection.isVideoMirrored = (position == .front)
            }
            if movieConnection.isVideoOrientationSupported {
                movieConnection.videoOrientation = .portrait
            }
        }
        captureSession.commitConfiguration()
    }
    
    /// Always target 4K (3840×2160) @ 30fps when the device supports it.
    private func applyMaxResolution30FPS(on device: AVCaptureDevice) {
        var fourKFormats: [AVCaptureDevice.Format] = []
        var fallbackFormat: AVCaptureDevice.Format?
        var fallbackPixels: Int32 = 0
        
        for format in device.formats {
            let dims = CMVideoFormatDescriptionGetDimensions(format.formatDescription)
            let supports30 = format.videoSupportedFrameRateRanges.contains {
                $0.minFrameRate <= videoTargetFPS && $0.maxFrameRate >= videoTargetFPS
            }
            guard supports30 else { continue }
            
            if dims.width == videoTargetWidth && dims.height == videoTargetHeight {
                fourKFormats.append(format)
                continue
            }
            
            let pixels = dims.width * dims.height
            if pixels > fallbackPixels {
                fallbackPixels = pixels
                fallbackFormat = format
            }
        }
        
        // Prefer full-res (non-binned) 4K with the widest FOV.
        let format: AVCaptureDevice.Format?
        let foundExact4K: Bool
        if !fourKFormats.isEmpty {
            foundExact4K = true
            format = fourKFormats.sorted { a, b in
                if a.isVideoBinned != b.isVideoBinned {
                    return !a.isVideoBinned && b.isVideoBinned
                }
                return a.videoFieldOfView > b.videoFieldOfView
            }.first
        } else {
            foundExact4K = false
            format = fallbackFormat
            EyeDetectorDebug.log("WARNING: 4K@30 not available on this camera — using highest 30fps format", category: "VIDEO")
        }
        
        guard let format else {
            EyeDetectorDebug.log("No 30fps format found — leaving device format unchanged", category: "VIDEO")
            return
        }
        
        do {
            try device.lockForConfiguration()
            device.activeFormat = format
            let frameDuration = CMTime(value: 1, timescale: CMTimeScale(videoTargetFPS))
            device.activeVideoMinFrameDuration = frameDuration
            device.activeVideoMaxFrameDuration = frameDuration
            let maxZoom = device.activeFormat.videoMaxZoomFactor
            device.videoZoomFactor = min(1.5, maxZoom)
            device.unlockForConfiguration()
            let dims = CMVideoFormatDescriptionGetDimensions(format.formatDescription)
            let minFD = device.activeVideoMinFrameDuration
            let fps = minFD.seconds > 0 ? 1.0 / minFD.seconds : 0
            EyeDetectorDebug.log(
                "Applied video format \(dims.width)x\(dims.height) @\(String(format: "%.1f", fps)) exact4K=\(foundExact4K) binned=\(format.isVideoBinned) fov=\(String(format: "%.1f", format.videoFieldOfView))",
                category: "VIDEO"
            )
        } catch {
            EyeDetectorDebug.log("Failed to apply 4K/30 format: \(error)", category: "VIDEO")
        }
    }
    
    private func setupLayers() {
        detectionLayer = CALayer()
        detectionLayer.frame = view.layer.bounds
        view.layer.addSublayer(detectionLayer)
    }
    
    private func setupModel() {
        do {
            let start = CFAbsoluteTimeGetCurrent()
            let model = try VNCoreMLModel(for: best().model)
            eyeDetectionRequest = VNCoreMLRequest(model: model) { _, _ in }
            eyeDetectionRequest?.imageCropAndScaleOption = .scaleFill
            EyeDetectorDebug.log("CoreML model loaded in \((CFAbsoluteTimeGetCurrent()-start)*1000) ms model=best cropAndScale=scaleFill", category: "MODEL")
        } catch {
            print("Error loading model: \(error)")
            EyeDetectorDebug.log("CoreML model load FAILED: \(error)", category: "MODEL")
        }
    }
    
    private func setupCaptureButton() {
        let buttonWidth: CGFloat = 70
        let buttonHeight: CGFloat = 70
        let xPosition = (view.bounds.width - buttonWidth) / 2
        let yPosition = view.bounds.height - buttonHeight - 50
        captureButton = UIButton(frame: CGRect(x: xPosition, y: yPosition, width: buttonWidth, height: buttonHeight))
        captureButton.backgroundColor = .gray
        captureButton.layer.cornerRadius = 35
        captureButton.layer.masksToBounds = true
        captureButton.addTarget(self, action: #selector(toggleFlash), for: .touchUpInside)
        captureButton.isEnabled = false
        view.addSubview(captureButton)
        
        flashView = UIView(frame: view.frame)
        flashView.backgroundColor = .white
        flashView.alpha = 0.0
        view.addSubview(flashView)
    }
    
    private func setupSwitchCameraButton() {
        switchCameraButton = UIButton(frame: CGRect(x: view.bounds.width - 110, y: 60, width: 100, height: 50))
        switchCameraButton.setTitle("Switch", for: .normal)
        switchCameraButton.backgroundColor = .gray
        switchCameraButton.layer.cornerRadius = 10
        switchCameraButton.layer.masksToBounds = true
        switchCameraButton.addTarget(self, action: #selector(switchCamera), for: .touchUpInside)
        view.addSubview(switchCameraButton)
    }
    
    private func setupCapturedImageView() {
        capturedImageView = UIImageView(frame: view.frame)
        capturedImageView.contentMode = .scaleAspectFit
        capturedImageView.isHidden = true
        view.addSubview(capturedImageView)
    }
    
    private func setupRetakeButton() {
        let buttonWidth: CGFloat = 100
        let buttonHeight: CGFloat = 50
        let xPosition = (view.bounds.width - buttonWidth) / 2
        let yPosition = view.bounds.height - buttonHeight - 50
        retakeButton = UIButton(frame: CGRect(x: xPosition, y: yPosition, width: buttonWidth, height: buttonHeight))
        retakeButton.setTitle("Retake", for: .normal)
        retakeButton.backgroundColor = .red
        retakeButton.layer.cornerRadius = 10
        retakeButton.layer.masksToBounds = true
        retakeButton.addTarget(self, action: #selector(retakePhoto), for: .touchUpInside)
        retakeButton.isHidden = true
        view.addSubview(retakeButton)
    }
    
    private func setupSaveButton() {
        saveButton = UIButton(frame: CGRect(x: view.bounds.width - 110, y: 60, width: 100, height: 50))
        saveButton.setTitle("Save", for: .normal)
        saveButton.layer.cornerRadius = 10
        saveButton.layer.masksToBounds = true
        saveButton.backgroundColor = .green
        saveButton.addTarget(self, action: #selector(savePhoto), for: .touchUpInside)
        saveButton.isHidden = true
        view.addSubview(saveButton)
    }
    
    private func setupFaceDetection() {
        faceDetectionRequest = VNDetectFaceLandmarksRequest()
    }
    
    private func setupCaptureModeLabel() {
        captureModeLabel = UILabel(frame: CGRect(x: 20, y: 60, width: 100, height: 30))
        captureModeLabel.textColor = .white
        captureModeLabel.font = UIFont.boldSystemFont(ofSize: 16)
        captureModeLabel.text = "Capture: Off"
        view.addSubview(captureModeLabel)
    }
    
    private func setupTextField() {
        let textFieldWidth: CGFloat = view.bounds.width - 40
        let textFieldHeight: CGFloat = 40
        let xPosition: CGFloat = 20
        let yPosition: CGFloat = captureButton.frame.minY - textFieldHeight - 20
        textField = UITextField(frame: CGRect(x: xPosition, y: yPosition, width: textFieldWidth, height: textFieldHeight))
        textField.borderStyle = .roundedRect
        textField.placeholder = "Enter text here"
        textField.returnKeyType = .done
        textField.delegate = self
        originalTextFieldFrame = textField.frame
        view.addSubview(textField)
    }
    
    private func setupMediaModeControl() {
        let width: CGFloat = view.bounds.width - 40
        let height: CGFloat = 36
        let xPosition: CGFloat = 20
        let yPosition: CGFloat = switchCameraButton.frame.maxY + 12
        mediaModeControl = UISegmentedControl(items: Self.visibleMediaModes.map { $0 == .quick ? "Quick" : "Video" })
        mediaModeControl.frame = CGRect(x: xPosition, y: yPosition, width: width, height: height)
        mediaModeControl.selectedSegmentIndex = 0
        mediaModeControl.addTarget(self, action: #selector(mediaModeChanged), for: .valueChanged)
        view.addSubview(mediaModeControl)
        syncVideoModeCache()
    }
    
    private func setupRadioButtons() {
        let radioButtonWidth: CGFloat = view.bounds.width - 40
        let radioButtonHeight: CGFloat = 40
        let xPosition: CGFloat = 20
        let yPosition: CGFloat = mediaModeControl.frame.maxY + 10
        radioButtonGroup = UISegmentedControl(items: ["LC", "RC", "AC"])
        radioButtonGroup.frame = CGRect(x: xPosition, y: yPosition, width: radioButtonWidth, height: radioButtonHeight)
        radioButtonGroup.selectedSegmentIndex = 0
        view.addSubview(radioButtonGroup)
    }
    
    private func setupVideoRecordingIndicator() {
        // Large centered circle loader (ImageGeneratingView-style) over the face preview.
        let indicator = UIView(frame: .zero)
        indicator.isUserInteractionEnabled = false
        indicator.isHidden = true
        indicator.backgroundColor = .clear
        
        let track = CAShapeLayer()
        track.fillColor = UIColor.clear.cgColor
        track.strokeColor = UIColor.white.withAlphaComponent(0.25).cgColor
        track.lineCap = .round
        indicator.layer.addSublayer(track)
        
        let progress = CAShapeLayer()
        progress.fillColor = UIColor.clear.cgColor
        progress.strokeColor = UIColor.white.cgColor
        progress.lineCap = .round
        progress.strokeStart = 0
        progress.strokeEnd = 0
        indicator.layer.addSublayer(progress)
        
        videoLoaderTrackLayer = track
        videoLoaderProgressLayer = progress
        videoRecordingIndicator = indicator
        view.addSubview(indicator)
        layoutVideoRecordingIndicator()
    }
    
    private func layoutVideoRecordingIndicator() {
        guard videoRecordingIndicator != nil else { return }
        let side = min(view.bounds.width, view.bounds.height) * 0.78
        let size = max(220, side)
        let lineWidth = max(8, size * 0.045)
        videoRecordingIndicator.bounds = CGRect(x: 0, y: 0, width: size, height: size)
        videoRecordingIndicator.center = CGPoint(x: view.bounds.midX, y: view.bounds.midY)
        
        let center = CGPoint(x: size / 2, y: size / 2)
        let radius = (size - lineWidth) / 2
        let circlePath = UIBezierPath(
            arcCenter: center,
            radius: radius,
            startAngle: -.pi / 2,
            endAngle: -.pi / 2 + (.pi * 2),
            clockwise: true
        )
        
        videoLoaderTrackLayer.frame = videoRecordingIndicator.bounds
        videoLoaderTrackLayer.path = circlePath.cgPath
        videoLoaderTrackLayer.lineWidth = lineWidth
        
        videoLoaderProgressLayer.frame = videoRecordingIndicator.bounds
        videoLoaderProgressLayer.path = circlePath.cgPath
        videoLoaderProgressLayer.lineWidth = lineWidth
    }
    
    private func setVideoRecordingIndicatorVisible(_ visible: Bool) {
        let apply = {
            self.layoutVideoRecordingIndicator()
            if visible {
                self.videoRecordingIndicator.isHidden = false
                self.startVideoRecordingLoader()
            } else {
                self.stopVideoRecordingLoader()
                self.videoRecordingIndicator.isHidden = true
            }
            EyeDetectorDebug.log(
                "Loader visible=\(visible) size=\(Int(self.videoRecordingIndicator.bounds.width)) center=(\(Int(self.videoRecordingIndicator.center.x)),\(Int(self.videoRecordingIndicator.center.y)))",
                category: "TIMING"
            )
        }
        if Thread.isMainThread {
            apply()
        } else {
            DispatchQueue.main.async(execute: apply)
        }
    }
    
    private func startVideoRecordingLoader() {
        stopVideoRecordingLoader()
        let postSeconds = Double(videoPostTriggerFrameCount) / videoTargetFPS
        // Decorative one-shot estimate only — never gates showing the video.
        // When export finishes we hide immediately; process does not wait on this.
        let estimatedProcessing = 2.0
        let duration = max(0.5, postSeconds + estimatedProcessing)
        videoLoaderProgressLayer.strokeEnd = 0
        let draw = CABasicAnimation(keyPath: "strokeEnd")
        draw.fromValue = 0
        draw.toValue = 1
        draw.duration = duration
        draw.timingFunction = CAMediaTimingFunction(name: .easeInEaseOut)
        draw.fillMode = .forwards
        draw.isRemovedOnCompletion = false
        videoLoaderProgressLayer.add(draw, forKey: "loaderDraw")
        EyeDetectorDebug.log(
            "Loader START one-shot duration=\(String(format: "%.3f", duration))s (estimate only; video shows when process done)",
            category: "TIMING"
        )
    }
    
    private func stopVideoRecordingLoader() {
        videoLoaderProgressLayer.removeAnimation(forKey: "loaderDraw")
        videoLoaderProgressLayer.removeAnimation(forKey: "loaderFinish")
        videoLoaderProgressLayer.strokeEnd = 0
    }
    
    /// Drops the loader immediately — never delays the caller / video preview.
    private func dismissVideoRecordingLoader() {
        let apply = {
            let progress = self.videoLoaderProgressLayer.presentation()?.strokeEnd ?? self.videoLoaderProgressLayer.strokeEnd
            self.stopVideoRecordingLoader()
            self.videoRecordingIndicator.isHidden = true
            EyeDetectorDebug.log(
                "Loader DISMISS at progress=\(String(format: "%.2f", progress)) — process done, showing video now (no wait)",
                category: "TIMING"
            )
        }
        if Thread.isMainThread {
            apply()
        } else {
            DispatchQueue.main.async(execute: apply)
        }
    }
    
    override func viewDidLayoutSubviews() {
        super.viewDidLayoutSubviews()
        layoutVideoRecordingIndicator()
    }
    
    // Setup label to display proximity info (without actual distance)
    private func setupDistanceLabel() {
        distanceLabel = UILabel(frame: CGRect(x: 20, y: 100, width: 250, height: 30))
        distanceLabel.textColor = .green
        distanceLabel.font = UIFont.boldSystemFont(ofSize: 16)
        distanceLabel.text = ""
        view.addSubview(distanceLabel)
    }
    
    // Setup live left and right eye counter labels in red, positioned below the radio buttons.
    private func setupEyeCountLabels() {
        let labelWidth: CGFloat = 150
        let labelHeight: CGFloat = 30
        let xPositionLeft: CGFloat = 20
        let xPositionRight: CGFloat = view.bounds.width - labelWidth - 20
        let yPosition = radioButtonGroup.frame.maxY + 28
        leftEyeCountLabel = UILabel(frame: CGRect(x: xPositionLeft, y: yPosition, width: labelWidth, height: labelHeight))
        rightEyeCountLabel = UILabel(frame: CGRect(x: xPositionRight, y: yPosition, width: labelWidth, height: labelHeight))
        leftEyeCountLabel.textColor = .red
        rightEyeCountLabel.textColor = .red
        leftEyeCountLabel.font = UIFont.boldSystemFont(ofSize: 16)
        rightEyeCountLabel.font = UIFont.boldSystemFont(ofSize: 16)
        // Initially set to zero.
        leftEyeCountLabel.text = "Right Eye: 0"
        rightEyeCountLabel.text = "Left Eye: 0"
        view.addSubview(leftEyeCountLabel)
        view.addSubview(rightEyeCountLabel)
    }
    
    // MARK: - Keyboard Handling
    func textFieldShouldReturn(_ textField: UITextField) -> Bool {
        textField.resignFirstResponder()
        return true
    }
    
    @objc private func keyboardWillShow(notification: NSNotification) {
        if let keyboardFrame = notification.userInfo?[UIResponder.keyboardFrameEndUserInfoKey] as? NSValue {
            let keyboardHeight = keyboardFrame.cgRectValue.height
            textField.frame.origin.y = view.bounds.height - keyboardHeight - textField.frame.height - 20
        }
    }
    
    @objc private func keyboardWillHide(notification: NSNotification) {
        textField.frame = originalTextFieldFrame
    }
    
    // MARK: - Button Actions
    @objc private func mediaModeChanged() {
        syncVideoModeCache()
        resetVideoBufferState()
        setVideoRecordingIndicatorVisible(false)
        teardownVideoPreview()
        capturedVideoURL = nil
        
        let videoMode = mediaMode == .video
        let use4K = uses4KLiveFrames
        DispatchQueue.global(qos: .userInitiated).async {
            self.captureSession.beginConfiguration()
            if let device = (self.captureSession.inputs.first as? AVCaptureDeviceInput)?.device {
                if use4K {
                    self.captureSession.sessionPreset = .inputPriority
                    self.applyMaxResolution30FPS(on: device)
                } else {
                    self.captureSession.sessionPreset = .high
                }
            }
            self.captureSession.commitConfiguration()
            let modeName: String
            switch self.mediaModeCached {
            case .photo: modeName = "Photo"
            case .quick: modeName = "Quick"
            case .video: modeName = "Video"
            }
            EyeDetectorDebug.log("Media mode -> \(modeName) preset=\(self.captureSession.sessionPreset.rawValue)", category: "VIDEO")
            DispatchQueue.main.async {
                if videoMode, self.isFlashOn {
                    self.startMovieRecordingIfNeeded()
                }
            }
        }
    }
    
    @objc private func toggleFlash() {
        isFlashOn.toggle()
        // Start counting eyes only when the camera button is pressed (flash turned on)
        shouldCountEyes = isFlashOn
        if isFlashOn {
            resetVideoBufferState()
            if isVideoMode {
                startMovieRecordingIfNeeded()
            }
        } else if isVideoMode {
            stopMovieRecording(cancel: true)
        }
        if currentCameraPosition == .front {
            if isFlashOn {
                originalBrightness = UIScreen.main.brightness
                UIScreen.main.brightness = 1.0
                // Keep preview readable in Video mode (UI overlay is not in the camera pipeline).
                flashView.alpha = isVideoMode ? 0.25 : 1.0
            } else {
                UIScreen.main.brightness = originalBrightness
                flashView.alpha = 0.0
            }
        } else {
            guard let backCamera = AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: .back) else { return }
            if backCamera.hasTorch {
                do {
                    try backCamera.lockForConfiguration()
                    backCamera.torchMode = isFlashOn ? .on : .off
                    if isFlashOn {
                        try backCamera.setTorchModeOn(level: AVCaptureDevice.maxAvailableTorchLevel)
                    }
                    backCamera.unlockForConfiguration()
                } catch {
                    print("Torch error: \(error)")
                }
            }
        }
        captureButton.backgroundColor = isFlashOn ? .yellow : .gray
        captureModeLabel.text = isFlashOn ? "Capture: On" : "Capture: Off"
        if isVideoMode {
            if !isFlashOn {
                setVideoRecordingIndicatorVisible(false)
            }
        }
        if !isFlashOn && currentCameraPosition == .back {
            guard let backCamera = AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: .back) else { return }
            if backCamera.hasTorch {
                do {
                    try backCamera.lockForConfiguration()
                    backCamera.torchMode = .off
                    backCamera.unlockForConfiguration()
                } catch {
                    print("Torch off error: \(error)")
                }
            }
        }
    }
    
    @objc private func switchCamera() {
        currentCameraPosition = (currentCameraPosition == .front) ? .back : .front
        UIView.transition(with: view, duration: 0.3, options: .transitionFlipFromLeft, animations: {
            self.configureCamera(for: self.currentCameraPosition)
            if let connection = self.previewLayer.connection {
                connection.automaticallyAdjustsVideoMirroring = false
                connection.isVideoMirrored = (self.currentCameraPosition == .front)
            }
        }, completion: nil)
    }
    
    @objc private func retakePhoto() {
        isFlashOn = false
        flashView.alpha = 0.0
        capturedImageView.isHidden = true
        capturedImageView.image = nil
        retakeButton.isHidden = true
        saveButton.isHidden = true
        captureButton.isHidden = false
        switchCameraButton.isHidden = false
        mediaModeControl.isHidden = false
        detectionLayer.isHidden = false
        teardownVideoPreview()
        capturedVideoURL = nil
        resetVideoBufferState()
        setVideoRecordingIndicatorVisible(false)
        // Start the capture session on a background thread
        DispatchQueue.global(qos: .userInitiated).async {
            self.captureSession.startRunning()
        }
        isCapturingImage = false
        captureButton.backgroundColor = .gray
        captureModeLabel.text = "Capture: Off"
        recordedBoundingBoxes.removeAll()
        frameCount = 0
        consecutiveOneEyeFrames = 0
        oneEyeLeftCount = 0
        oneEyeRightCount = 0
        lastCoveredUncoveredEye = nil
        capturedImage = nil
        capturedImageDataWithMetadata = nil
        hasSavedCurrentPhoto = false
        // Reset counter flag when retaking photo
        shouldCountEyes = false
        if currentCameraPosition == .front {
            UIScreen.main.brightness = originalBrightness
        }
    }
    
    @objc private func savePhoto() {
        if hasSavedCurrentPhoto {
            showSaveAlert(title: "Already Saved", message: "already saved")
            return
        }
        
        if let videoURL = capturedVideoURL {
            saveCapturedVideo(at: videoURL)
            return
        }
        
        guard let imageData = capturedImageDataWithMetadata else {
            EyeDetectorDebug.log("savePhoto aborted: capturedImageDataWithMetadata is nil", category: "SAVE")
            return
        }
        EyeDetectorDebug.log("savePhoto begin bytes=\(imageData.count)", category: "SAVE")
        EyeDetectorDebug.metadataFromJPEGData(imageData, label: "PRE-SAVE JPEG BYTES (what we will write to Photos)")

        PHPhotoLibrary.requestAuthorization(for: .addOnly) { status in
            EyeDetectorDebug.log("PHPhotoLibrary auth status=\(status.rawValue) (0=notDetermined,1=restricted,2=denied,3=authorized,4=limited)", category: "SAVE")
            guard status == .authorized || status == .limited else {
                DispatchQueue.main.async {
                    self.showSaveAlert(title: "Permission Needed", message: "Allow photo library access to save images with camera metadata.")
                }
                return
            }
            var localId: String?
            PHPhotoLibrary.shared().performChanges({
                let request = PHAssetCreationRequest.forAsset()
                request.addResource(with: .photo, data: imageData, options: nil)
                localId = request.placeholderForCreatedAsset?.localIdentifier
                EyeDetectorDebug.log("PHAssetCreationRequest placeholderId=\(localId ?? "nil")", category: "SAVE")
            }) { success, error in
                DispatchQueue.main.async {
                    EyeDetectorDebug.log("performChanges success=\(success) error=\(String(describing: error)) localId=\(localId ?? "nil")", category: "SAVE")
                    if success {
                        self.hasSavedCurrentPhoto = true
                        self.debugLastSavedLocalIdentifier = localId
                        // Do not fetch the saved asset for readback: that requires
                        // NSPhotoLibraryUsageDescription (full library read). We only have add-only access.
                        EyeDetectorDebug.log("Save OK — skipping Photos readback (add-only permission). PRE-SAVE dump already verified TIFF Model.", category: "SAVE")
                        self.showSaveAlert(title: "Saved!", message: "Your photo has been saved with camera metadata.")
                    } else {
                        self.showSaveAlert(title: "Save Failed", message: error?.localizedDescription ?? "Unknown error")
                    }
                    self.isCapturingImage = false
                }
            }
        }
    }
    
    private func saveCapturedVideo(at url: URL) {
        EyeDetectorDebug.log("saveCapturedVideo begin path=\(url.lastPathComponent)", category: "SAVE")
        PHPhotoLibrary.requestAuthorization(for: .addOnly) { status in
            guard status == .authorized || status == .limited else {
                DispatchQueue.main.async {
                    self.showSaveAlert(title: "Permission Needed", message: "Allow photo library access to save videos.")
                }
                return
            }
            var localId: String?
            PHPhotoLibrary.shared().performChanges({
                let request = PHAssetCreationRequest.forAsset()
                request.addResource(with: .video, fileURL: url, options: nil)
                localId = request.placeholderForCreatedAsset?.localIdentifier
            }) { success, error in
                DispatchQueue.main.async {
                    EyeDetectorDebug.log("video save success=\(success) error=\(String(describing: error)) localId=\(localId ?? "nil")", category: "SAVE")
                    if success {
                        self.hasSavedCurrentPhoto = true
                        self.debugLastSavedLocalIdentifier = localId
                        self.showSaveAlert(title: "Saved!", message: "Your clip has been saved with camera model and lens metadata.")
                    } else {
                        self.showSaveAlert(title: "Save Failed", message: error?.localizedDescription ?? "Unknown error")
                    }
                    self.isCapturingImage = false
                }
            }
        }
    }
    
    private func showSaveAlert(title: String, message: String) {
        let alertController = UIAlertController(title: title, message: message, preferredStyle: .alert)
        alertController.addAction(UIAlertAction(title: "OK", style: .default))
        let host = presentedViewController ?? self
        host.present(alertController, animated: true)
    }
    
    // MARK: - Alert for Mismatch
    private func showAlert(selected: String, result: String) {
        let alertController = UIAlertController(title: "Mismatch Detected", message: "You selected: \(selected)\nDetection: \(result)", preferredStyle: .alert)
        alertController.addAction(UIAlertAction(title: "OK", style: .default))
        present(alertController, animated: true)
    }
    
    // MARK: - Vision Handling
    private func processDetections(
        faceResults: [VNFaceObservation],
        eyeResults: [VNRecognizedObjectObservation],
        sampleBuffer: CMSampleBuffer
    ) {
        let uiStart = CFAbsoluteTimeGetCurrent()
        DispatchQueue.main.async {
            guard self.detectionLayer != nil,
                  self.distanceLabel != nil,
                  self.captureButton != nil else {
                EyeDetectorDebug.log("processDetections skipped: UI not ready yet", category: "PERF")
                return
            }
            self.detectionLayer.sublayers?.removeAll()
            
            // Update distance label based on detected face proximity
            if let face = faceResults.first {
                let distance = self.estimateDistance(from: face)
                if distance < 20 {
                    self.distanceLabel.text = "Too Close"
                } else if distance > 50 {
                    self.distanceLabel.text = "Too Far"
                } else {
                    self.distanceLabel.text = ""
                }
            }
            
            for face in faceResults {
                _ = self.transformBoundingBox(face.boundingBox)
            }
            
            // Eyes are detected by the Core ML model (best); face landmarks only label left vs right.
            let confidentEyeResults = eyeResults.filter { $0.confidence > 0.6 }
            
            if self.isFlashOn && self.areEyesProperlySpaced(confidentEyeResults) {
                if confidentEyeResults.count == 2 && !self.isCapturingImage {
                    // Video trigger is handled on the capture queue with the frame's PTS
                    // (see captureOutput) so the #UNC marker lines up with the real uncover frame.
                    if !self.isVideoMode {
                        self.isCapturingImage = true
                        if self.isQuickMode {
                            EyeDetectorDebug.log("Auto-capture Quick: saving the triggering live frame (no photo capture)", category: "CAPTURE")
                            self.captureQuickFrame(from: sampleBuffer)
                        } else {
                            EyeDetectorDebug.log("Auto-capture Photo: system flash", category: "CAPTURE")
                            DispatchQueue.main.asyncAfter(deadline: .now() + 0.05) {
                                self.captureImage()
                            }
                        }
                    }
                }
            }
            
            if confidentEyeResults.count == 1 {
                if let detection = confidentEyeResults.first,
                   let face = faceResults.first,
                   let detectedEye = self.eyeSideForModelBoundingBox(
                       detection.boundingBox,
                       face: face
                   ) {
                    // Track the eye that performed the cover/uncover action.
                    // If the detected (visible) eye is left, right eye was covered.
                    self.lastCoveredUncoveredEye = (detectedEye == "left") ? "R" : "L"

                    if detectedEye == "left" {
                        self.oneEyeRightCount += 1
                    } else {
                        self.oneEyeLeftCount += 1
                    }
                    self.oneEyeDetectionWindow.append(true)
                } else {
                    self.oneEyeDetectionWindow.append(false)
                }
            } else {
                self.oneEyeDetectionWindow.append(false)
            }
            
            if self.oneEyeDetectionWindow.count > self.windowSize {
                self.oneEyeDetectionWindow.removeFirst()
            }
            
            let oneEyeDetectedInWindow = self.oneEyeDetectionWindow.filter { $0 }.count
            
            self.captureButton.isEnabled = (oneEyeDetectedInWindow >= self.windowSize / 2)
            self.captureButton.backgroundColor = self.captureButton.isEnabled ? .white : .gray
            
            for observation in confidentEyeResults {
                let transformedRect = self.transformBoundingBox(observation.boundingBox)
                self.drawBoundingBox(rect: transformedRect, color: UIColor.blue.cgColor, confidence: observation.confidence)
                self.recordedBoundingBoxes.append(transformedRect)
                if self.recordedBoundingBoxes.count > self.maxFrames {
                    self.recordedBoundingBoxes.removeFirst()
                }
            }
            
            //debugging on-screen
            // Update the live eye counter labels only if counting is enabled.
            if self.shouldCountEyes {
                self.leftEyeCountLabel?.text = "Right Eye: \(self.oneEyeLeftCount)"
                self.rightEyeCountLabel?.text = "Left Eye: \(self.oneEyeRightCount)"
            }
            
            self.updateCaptureResult()

            let uiMs = (CFAbsoluteTimeGetCurrent() - uiStart) * 1000
            self.debugUIUpdateMsSum += uiMs
            self.debugUIUpdateSampleCount += 1
        }
    }
    
    // MARK: - Capture Result Update (Mode-Specific)
    private func updateCaptureResult() {
        guard radioButtonGroup != nil else {
            captureResult = "None"
            result = captureResult
            return
        }
        let selectedMode = radioButtonGroup.titleForSegment(at: radioButtonGroup.selectedSegmentIndex) ?? "LC"
        switch selectedMode {
        case "LC":
            if oneEyeLeftCount >= 10 && oneEyeRightCount <= 5 {
                captureResult = "LC"
            } else if oneEyeRightCount >= 10 && oneEyeLeftCount <= 5 {
                captureResult = "Did you Mean RC"
            } else if oneEyeLeftCount >= 10 && oneEyeRightCount >= 10 {
                captureResult = "Did You Mean AC"
            } else {
                captureResult = "None"
            }
        case "RC":
            if oneEyeRightCount >= 10 && oneEyeLeftCount <= 5 {
                captureResult = "RC"
            } else if oneEyeLeftCount >= 10 && oneEyeRightCount <= 5 {
                captureResult = "LC"
            } else if oneEyeLeftCount >= 10 && oneEyeRightCount >= 10 {
                captureResult = "Did You Mean AC"
            } else {
                captureResult = "None"
            }
        case "AC":
            if oneEyeLeftCount >= 10 && oneEyeRightCount >= 10 {
                captureResult = "AC"
            } else if oneEyeLeftCount >= 10 && oneEyeRightCount <= 5 {
                captureResult = "Did you Mean LC"
            } else if oneEyeRightCount >= 10 && oneEyeLeftCount <= 5 {
                captureResult = "Did you Mean RC"
            }
        default:
            captureResult = "None"
        }
        self.result = captureResult
    }

    /// What the user actually did, derived from eye counters (independent of selected mode).
    private func detectedActionOverlayText() -> String {
        if oneEyeLeftCount >= 10 && oneEyeRightCount >= 10 {
            if let eye = lastCoveredUncoveredEye {
                return "AC#\(eye)"
            }
            return "AC"
        }
        if oneEyeLeftCount >= 10 && oneEyeRightCount <= 5 {
            return "LC"
        }
        if oneEyeRightCount >= 10 && oneEyeLeftCount <= 5 {
            return "RC"
        }
        return "None"
    }
    
    // MARK: - Label Core ML eye boxes with face landmarks

    /// Labels a Core ML eye bounding box as the subject's `"left"` or `"right"` eye by comparing
    /// the model box to Apple Vision `leftEye` / `rightEye` landmark regions. Does not detect eyes.
    private func eyeSideForModelBoundingBox(
        _ modelEyeBox: CGRect,
        face: VNFaceObservation
    ) -> String? {
        guard let landmarks = face.landmarks,
              let leftEyeRegion = landmarks.leftEye,
              let rightEyeRegion = landmarks.rightEye,
              let leftCentroid = landmarkCentroidInImageSpace(leftEyeRegion, face: face),
              let rightCentroid = landmarkCentroidInImageSpace(rightEyeRegion, face: face) else {
            return nil
        }

        let modelCenter = CGPoint(x: modelEyeBox.midX, y: modelEyeBox.midY)
        let distanceToLeft = modelCenter.distance(to: leftCentroid)
        let distanceToRight = modelCenter.distance(to: rightCentroid)
        let side = distanceToLeft <= distanceToRight ? "left" : "right"
        if currentCameraPosition == .back {
            return side == "left" ? "right" : "left"
        }
        return side
    }

    private func landmarkCentroidInImageSpace(
        _ region: VNFaceLandmarkRegion2D,
        face: VNFaceObservation
    ) -> CGPoint? {
        let points = region.normalizedPoints
        guard !points.isEmpty else { return nil }

        let faceBox = face.boundingBox
        var sumX: CGFloat = 0
        var sumY: CGFloat = 0
        for point in points {
            sumX += faceBox.origin.x + point.x * faceBox.width
            sumY += faceBox.origin.y + point.y * faceBox.height
        }
        let count = CGFloat(points.count)
        return CGPoint(x: sumX / count, y: sumY / count)
    }

    /// Convert a normalized bounding box to view coordinates.
    private func transformBoundingBox(_ boundingBox: CGRect) -> CGRect {
        let width = boundingBox.width * view.bounds.width
        let height = boundingBox.height * view.bounds.height
        let x = boundingBox.origin.x * view.bounds.width
        let y = (1 - boundingBox.origin.y - boundingBox.height) * view.bounds.height
        return CGRect(x: x, y: y, width: width, height: height)
    }
    
    private func drawBoundingBox(rect: CGRect, color: CGColor, confidence: VNConfidence? = nil) {
        let boxLayer = CAShapeLayer()
        boxLayer.frame = rect
        boxLayer.borderColor = color
        boxLayer.borderWidth = 2.0
        detectionLayer.addSublayer(boxLayer)
        
        if let confidence = confidence {
            let confidenceLabel = CATextLayer()
            confidenceLabel.string = String(format: "%.2f", confidence)
            confidenceLabel.fontSize = 14
            confidenceLabel.foregroundColor = UIColor.white.cgColor
            confidenceLabel.backgroundColor = UIColor.black.cgColor
            confidenceLabel.alignmentMode = .center
            confidenceLabel.frame = CGRect(x: rect.origin.x, y: rect.origin.y - 20, width: 50, height: 20)
            detectionLayer.addSublayer(confidenceLabel)
        }
    }
    
    private func captureImage() {
        EyeDetectorDebug.log("captureImage() called camera=\(currentCameraPosition == .front ? "front" : "back") mode=Photo systemFlash=on", category: "CAPTURE")
        let settings = AVCapturePhotoSettings()
        settings.isHighResolutionPhotoEnabled = true
        
        if let photoOutputConnection = self.photoOutput.connection(with: .video) {
            if photoOutputConnection.isVideoMirroringSupported {
                photoOutputConnection.isVideoMirrored = (currentCameraPosition == .front)
            }
        }
        settings.flashMode = isFlashOn ? .on : .off
        
        if let photoFormat = settings.availablePreviewPhotoPixelFormatTypes.first {
            settings.previewPhotoFormat = [
                kCVPixelBufferPixelFormatTypeKey as String: photoFormat,
                kCVPixelBufferWidthKey as String: UIScreen.main.bounds.width * UIScreen.main.scale,
                kCVPixelBufferHeightKey as String: UIScreen.main.bounds.height * UIScreen.main.scale
            ]
        }
        photoOutput.capturePhoto(with: settings, delegate: self)
    }
    
    func captureOutput(_ output: AVCaptureOutput, didOutput sampleBuffer: CMSampleBuffer, from connection: AVCaptureConnection) {
        let samplePTS = CMSampleBufferGetPresentationTimeStamp(sampleBuffer)
        // Map this buffer onto the movie-file timeline. recordedDuration lags the frame
        // Vision analyzes, so stamping with it puts #UNC early — use capture PTS instead.
        var frameMovieTime: CMTime = .invalid
        if isVideoMode, isFlashOn, movieFileOutput?.isRecording == true {
            if !movieCaptureOriginPTS.isValid {
                let alreadyRecorded = movieFileOutput.recordedDuration
                if alreadyRecorded.isValid, alreadyRecorded.seconds >= 0 {
                    movieCaptureOriginPTS = CMTimeSubtract(samplePTS, alreadyRecorded)
                } else {
                    movieCaptureOriginPTS = samplePTS
                }
                movieOriginWallTime = CFAbsoluteTimeGetCurrent()
                let wallSinceStart = movieRecordWallStart > 0 ? movieOriginWallTime - movieRecordWallStart : -1
                EyeDetectorDebug.log(
                    "ORIGIN lock samplePTS=\(String(format: "%.3f", samplePTS.seconds))s recorded=\(String(format: "%.3f", alreadyRecorded.seconds))s wallSinceStart=\(String(format: "%.3f", wallSinceStart))s",
                    category: "TIMING"
                )
            }
            frameMovieTime = CMTimeSubtract(samplePTS, movieCaptureOriginPTS)
            
            // Periodic PTS vs wall-clock vs MovieFileOutput.recordedDuration
            videoTimingLogCounter += 1
            let nowWall = CFAbsoluteTimeGetCurrent()
            if nowWall - videoTimingLastLogWall >= 0.5 {
                videoTimingLastLogWall = nowWall
                let wallElapsed = movieRecordWallStart > 0 ? nowWall - movieRecordWallStart : -1
                let recorded = movieFileOutput.recordedDuration.seconds
                let stopLeft: String = {
                    guard let stopAt = movieStopAtTime, frameMovieTime.isValid else { return "n/a" }
                    return String(format: "%.3f", CMTimeSubtract(stopAt, frameMovieTime).seconds)
                }()
                EyeDetectorDebug.log(
                    "LIVE #\(videoTimingLogCounter) movieT=\(String(format: "%.3f", frameMovieTime.seconds))s recorded=\(String(format: "%.3f", recorded))s wall=\(String(format: "%.3f", wallElapsed))s Δ(movie-recorded)=\(String(format: "%.3f", frameMovieTime.seconds - recorded))s Δ(wall-movie)=\(String(format: "%.3f", wallElapsed - frameMovieTime.seconds))s trigger=\(movieTriggerTime.map { String(format: "%.3f", $0.seconds) } ?? "nil") stopIn=\(stopLeft)s",
                    category: "TIMING"
                )
            }
            
            if let stopAt = movieStopAtTime, frameMovieTime.isValid, frameMovieTime >= stopAt {
                movieStopAtTime = nil
                movieStopRequestWallTime = CFAbsoluteTimeGetCurrent()
                let wallSinceTrigger = movieTriggerWallTime > 0 ? movieStopRequestWallTime - movieTriggerWallTime : -1
                EyeDetectorDebug.log(
                    "STOP reach movieT=\(String(format: "%.3f", frameMovieTime.seconds))s stopAt=\(String(format: "%.3f", stopAt.seconds))s wallSinceTrigger=\(String(format: "%.3f", wallSinceTrigger))s expectedPost=\(String(format: "%.3f", videoPostRollDuration.seconds))s",
                    category: "TIMING"
                )
                DispatchQueue.main.async {
                    self.stopMovieRecording(cancel: false)
                }
            }
        }
        
        if debugIsProcessingFrame {
            debugDroppedFrames += 1
            return
        }
        debugIsProcessingFrame = true
        defer { debugIsProcessingFrame = false }

        guard let pixelBuffer = CMSampleBufferGetImageBuffer(sampleBuffer) else { return }
        guard let eyeDetectionRequest = eyeDetectionRequest else {
            EyeDetectorDebug.log("eyeDetectionRequest is nil — skip frame", category: "PERF")
            return
        }
        guard let faceDetectionRequest = faceDetectionRequest else {
            EyeDetectorDebug.log("faceDetectionRequest is nil — skip frame", category: "PERF")
            return
        }

        debugFrameIndex += 1
        let width = CVPixelBufferGetWidth(pixelBuffer)
        let height = CVPixelBufferGetHeight(pixelBuffer)
        let orientation: CGImagePropertyOrientation = currentCameraPosition == .front ? .leftMirrored : .right
        let requestHandler = VNImageRequestHandler(cvPixelBuffer: pixelBuffer, orientation: orientation, options: [:])
        let visionStart = CFAbsoluteTimeGetCurrent()
        do {
            try requestHandler.perform([faceDetectionRequest, eyeDetectionRequest])
        } catch {
            EyeDetectorDebug.log("Vision perform error: \(error)", category: "PERF")
            return
        }
        let visionMs = (CFAbsoluteTimeGetCurrent() - visionStart) * 1000
        debugVisionMsSum += visionMs
        debugVisionSampleCount += 1

        let now = CFAbsoluteTimeGetCurrent()
        if now - debugLastPerfLogTime > 2.0 {
            let avgVision = debugVisionSampleCount > 0 ? debugVisionMsSum / Double(debugVisionSampleCount) : 0
            let avgUI = debugUIUpdateSampleCount > 0 ? debugUIUpdateMsSum / Double(debugUIUpdateSampleCount) : 0
            EyeDetectorDebug.log(
                "PERF snapshot frame#=\(debugFrameIndex) buffer=\(width)x\(height) visionMs=\(String(format: "%.1f", visionMs)) avgVisionMs=\(String(format: "%.1f", avgVision)) avgUIQueueLagMs=\(String(format: "%.1f", avgUI)) droppedWhileBusy=\(debugDroppedFrames) thermal=\(ProcessInfo.processInfo.thermalState.rawValue) faces=\((faceDetectionRequest.results as? [VNFaceObservation])?.count ?? -1) eyes=\((eyeDetectionRequest.results as? [VNRecognizedObjectObservation])?.count ?? -1)",
                category: "PERF"
            )
            debugLastPerfLogTime = now
            debugVisionMsSum = 0
            debugVisionSampleCount = 0
            debugUIUpdateMsSum = 0
            debugUIUpdateSampleCount = 0
            debugDroppedFrames = 0
        }

        let faceResults = faceDetectionRequest.results as? [VNFaceObservation] ?? []
        let eyeResults = eyeDetectionRequest.results as? [VNRecognizedObjectObservation] ?? []
        
        // Stamp trigger to THIS analyzed buffer's movie time (PTS-aligned), not recordedDuration.
        if isVideoMode,
           isFlashOn,
           !isCapturingImage,
           movieFileOutput?.isRecording == true,
           movieTriggerTime == nil,
           frameMovieTime.isValid,
           frameMovieTime >= videoPreRollDuration {
            let confident = eyeResults.filter { $0.confidence > 0.6 }
            if confident.count == 2, areEyesProperlySpaced(confident) {
                let triggerPTS = frameMovieTime
                DispatchQueue.main.async {
                    guard !self.isCapturingImage else { return }
                    self.isCapturingImage = true
                    EyeDetectorDebug.log(
                        "Auto-capture VIDEO trigger at movieTime=\(String(format: "%.3f", triggerPTS.seconds))s",
                        category: "VIDEO"
                    )
                    self.beginVideoClipCapture(atMovieTime: triggerPTS)
                }
            }
        }
        
        processDetections(faceResults: faceResults, eyeResults: eyeResults, sampleBuffer: sampleBuffer)
    }
    
    func photoOutput(_ output: AVCapturePhotoOutput, didFinishProcessingPhoto photo: AVCapturePhoto, error: Error?) {
        // Silent still used only to copy real lens / focal EXIF onto the video clip.
        if isHarvestingVideoCameraEXIF {
            isHarvestingVideoCameraEXIF = false
            if let error {
                EyeDetectorDebug.log("Video EXIF harvest photo failed: \(error)", category: "META")
                finishVideoEXIFHarvest(with: nil)
                return
            }
            // iPhone 15+: photo.metadata is often incomplete; prefer properties embedded in the image bytes.
            var merged = photo.metadata
            if let imageData = photo.fileDataRepresentation() {
                let fileProps = imageMetadataProperties(from: imageData)
                EyeDetectorDebug.dumpMetadata(photo.metadata, label: "VIDEO EXIF HARVEST photo.metadata")
                EyeDetectorDebug.dumpMetadata(fileProps, label: "VIDEO EXIF HARVEST fileData properties")
                merged = mergePhotoMetadataDictionaries(merged, fileProps)
            } else {
                EyeDetectorDebug.dumpMetadata(photo.metadata, label: "VIDEO EXIF HARVEST photo.metadata (no fileData)")
            }
            applyHarvestedPhotoEXIF(merged)
            return
        }
        
        EyeDetectorDebug.log("didFinishProcessingPhoto begin error=\(String(describing: error))", category: "CAPTURE")
        guard error == nil else {
            print("Error capturing photo: \(error!.localizedDescription)")
            return
        }
        guard let imageData = photo.fileDataRepresentation() else {
            EyeDetectorDebug.log("fileDataRepresentation() returned nil", category: "CAPTURE")
            return
        }
        EyeDetectorDebug.log("raw capture JPEG bytes=\(imageData.count)", category: "CAPTURE")
        EyeDetectorDebug.metadataFromJPEGData(imageData, label: "RAW CAPTURE fileDataRepresentation()")
        EyeDetectorDebug.dumpMetadata(photo.metadata, label: "RAW CAPTURE photo.metadata")

        guard let image = UIImage(data: imageData) else {
            EyeDetectorDebug.log("UIImage(data:) failed", category: "CAPTURE")
            return
        }
        presentCapturedStill(image, metadata: photo.metadata)
    }
    
    /// Quick mode: save the exact live frame that triggered detection (no new photo capture).
    private func captureQuickFrame(from sampleBuffer: CMSampleBuffer) {
        let start = CFAbsoluteTimeGetCurrent()
        guard let pixelBuffer = CMSampleBufferGetImageBuffer(sampleBuffer) else {
            EyeDetectorDebug.log("Quick frame: no pixel buffer", category: "CAPTURE")
            isCapturingImage = false
            return
        }
        let ciImage = CIImage(cvPixelBuffer: pixelBuffer)
        guard let cgImage = quickFrameContext.createCGImage(ciImage, from: ciImage.extent) else {
            EyeDetectorDebug.log("Quick frame: CGImage render failed", category: "CAPTURE")
            isCapturingImage = false
            return
        }
        // Same orientation used for Vision on these buffers.
        let orientation: UIImage.Orientation = currentCameraPosition == .front ? .leftMirrored : .right
        let image = UIImage(cgImage: cgImage, scale: 1.0, orientation: orientation)
        
        var metadata: [String: Any] = [:]
        if let attachments = CMCopyDictionaryOfAttachments(allocator: nil, target: sampleBuffer, attachmentMode: kCMAttachmentMode_ShouldPropagate) as? [String: Any] {
            metadata = attachments
        }
        EyeDetectorDebug.log("Quick frame converted ms=\(String(format: "%.1f", (CFAbsoluteTimeGetCurrent() - start) * 1000)) size=\(cgImage.width)x\(cgImage.height) metadataKeys=\(metadata.keys.sorted())", category: "CAPTURE")
        presentCapturedStill(image, metadata: metadata)
    }
    
    /// Shared review/metadata path for a captured still (photo output or Quick live frame).
    private func presentCapturedStill(_ image: UIImage, metadata: [String: Any]) {
        EyeDetectorDebug.log("Captured UIImage size=\(image.size) scale=\(image.scale) cgImage=\(image.cgImage != nil) orientation=\(image.imageOrientation.rawValue)", category: "CAPTURE")
        EyeDetectorDebug.log("Device at capture: id=\(currentDeviceIdentifier()) name=\(currentDeviceModelName())", category: "DEVICE")

        let overlayStart = CFAbsoluteTimeGetCurrent()
        let overlayedImage = overlayTextAndRadioButton(on: image)
        EyeDetectorDebug.log("overlay render ms=\((CFAbsoluteTimeGetCurrent()-overlayStart)*1000) size=\(overlayedImage.size)", category: "CAPTURE")

        capturedImageView.image = overlayedImage
        capturedImageView.isHidden = false
        retakeButton.isHidden = false
        saveButton.isHidden = false
        captureButton.isHidden = true
        switchCameraButton.isHidden = true
        detectionLayer.isHidden = true
        captureSession.stopRunning()
        capturedImage = overlayedImage

        let metaStart = CFAbsoluteTimeGetCurrent()
        capturedImageDataWithMetadata = jpegDataPreservingCameraMetadata(
            from: overlayedImage,
            originalMetadata: metadata
        )
        hasSavedCurrentPhoto = false
        EyeDetectorDebug.log("jpegDataPreservingCameraMetadata ms=\((CFAbsoluteTimeGetCurrent()-metaStart)*1000) outBytes=\(capturedImageDataWithMetadata?.count ?? -1)", category: "META")
        if let out = capturedImageDataWithMetadata {
            EyeDetectorDebug.metadataFromJPEGData(out, label: "AFTER RE-ENCODE (our JPEG before save)")
        } else {
            EyeDetectorDebug.log("jpegDataPreservingCameraMetadata returned nil", category: "META")
        }

        // Keep true until Retake so late video frames cannot fire another capture.
        isCapturingImage = true
        
        // First, update the capture result based on the counters.
        updateCaptureResult()
        let selectedSegmentText = radioButtonGroup.titleForSegment(at: radioButtonGroup.selectedSegmentIndex) ?? ""
        EyeDetectorDebug.log("captureResult=\(captureResult) selected=\(selectedSegmentText) leftCount=\(oneEyeLeftCount) rightCount=\(oneEyeRightCount) lastEye=\(lastCoveredUncoveredEye ?? "nil")", category: "CAPTURE")
        if selectedSegmentText != self.captureResult {
            showAlert(selected: selectedSegmentText, result: self.captureResult)
        }
        
        // After processing is done, reset the counters.
        oneEyeLeftCount = 0
        oneEyeRightCount = 0
        lastCoveredUncoveredEye = nil
        leftEyeCountLabel.text = "Right Eye: 0"
        rightEyeCountLabel.text = "Left Eye: 0"
    }
    
    private func overlayTextAndRadioButton(
        on image: UIImage,
        actionText: String? = nil,
        patientName: String? = nil,
        deviceName: String? = nil
    ) -> UIImage {
        let format = UIGraphicsImageRendererFormat()
        format.scale = image.scale
        format.opaque = true
        let renderer = UIGraphicsImageRenderer(size: image.size, format: format)
        return renderer.image { _ in
            image.draw(at: .zero)
            let textAttributes: [NSAttributedString.Key: Any] = [
                .font: UIFont.boldSystemFont(ofSize: 150),
                .foregroundColor: UIColor.red
            ]
            let horizontalPadding: CGFloat = 40
            let verticalPadding: CGFloat = 20

            // LC/RC/AC at top: left edge of label starts on the vertical center line.
            let modeText = (actionText ?? detectedActionOverlayText()) as NSString
            let modeBoxY: CGFloat = 30
            drawOverlayLabel(
                modeText,
                at: CGPoint(x: image.size.width / 2, y: modeBoxY),
                attributes: textAttributes,
                horizontalPadding: horizontalPadding,
                verticalPadding: verticalPadding,
                textAlignment: .left
            )

            // Patient name (text field) top-left.
            let text = patientName ?? (textField?.text ?? "")
            if !text.isEmpty {
                drawOverlayLabel(
                    text as NSString,
                    at: CGPoint(x: 30, y: 30),
                    attributes: textAttributes,
                    horizontalPadding: horizontalPadding,
                    verticalPadding: verticalPadding
                )
            }
            drawOverlayLabel(
                (deviceName ?? currentDeviceModelName()) as NSString,
                at: CGPoint(x: 30, y: 220),
                attributes: textAttributes,
                horizontalPadding: horizontalPadding,
                verticalPadding: verticalPadding
            )
        }
    }

    private func drawOverlayLabel(
        _ text: NSString,
        at origin: CGPoint,
        attributes: [NSAttributedString.Key: Any],
        horizontalPadding: CGFloat,
        verticalPadding: CGFloat,
        textAlignment: NSTextAlignment = .left
    ) {
        var attrs = attributes
        let paragraph = NSMutableParagraphStyle()
        paragraph.alignment = textAlignment
        attrs[.paragraphStyle] = paragraph

        let textSize = text.boundingRect(
            with: CGSize(width: CGFloat.greatestFiniteMagnitude, height: CGFloat.greatestFiniteMagnitude),
            options: [.usesLineFragmentOrigin, .usesFontLeading],
            attributes: attrs,
            context: nil
        ).size
        let roundedWidth = ceil(textSize.width)
        let roundedHeight = ceil(textSize.height)

        let box = CGRect(
            x: origin.x,
            y: origin.y,
            width: roundedWidth + horizontalPadding * 2,
            height: roundedHeight + verticalPadding * 2
        )
        UIColor.white.setFill()
        UIBezierPath(roundedRect: box, cornerRadius: 16).fill()
        text.draw(
            in: CGRect(
                x: origin.x + horizontalPadding,
                y: origin.y + verticalPadding,
                width: roundedWidth,
                height: roundedHeight
            ),
            withAttributes: attrs
        )
    }

    /// Re-encodes the overlaid image as JPEG while copying EXIF / TIFF / MakerApple and related camera tags.
    private func jpegDataPreservingCameraMetadata(
        from image: UIImage,
        originalMetadata: [String: Any]
    ) -> Data? {
        guard let cgImage = image.cgImage else {
            EyeDetectorDebug.log("jpeg encode aborted: cgImage nil", category: "META")
            return nil
        }

        let data = NSMutableData()
        guard let destination = CGImageDestinationCreateWithData(
            data,
            UTType.jpeg.identifier as CFString,
            1,
            nil
        ) else {
            EyeDetectorDebug.log("jpeg encode aborted: CGImageDestinationCreateWithData failed", category: "META")
            return nil
        }

        // Overlay pixels are upright; keep camera tags but normalize orientation.
        var metadata = originalMetadata
        metadata[kCGImagePropertyOrientation as String] = 1

        let deviceId = currentDeviceIdentifier()
        let deviceModel = currentDeviceModelName()
        EyeDetectorDebug.log("Writing TIFF Make/Model. id=\(deviceId) model=\(deviceModel)", category: "META")

        var tiff = dictionary(from: metadata[kCGImagePropertyTIFFDictionary as String])
        EyeDetectorDebug.log("Original TIFF keys before write: \(Array(tiff.keys).sorted())", category: "META")
        EyeDetectorDebug.log("Original TIFF Model before write: \(String(describing: tiff[kCGImagePropertyTIFFModel as String]))", category: "META")
        tiff[kCGImagePropertyTIFFOrientation as String] = 1
        tiff[kCGImagePropertyTIFFMake as String] = "Apple"
        // Force marketing model name into metadata (iPhone 15+ capture metadata is often incomplete).
        tiff[kCGImagePropertyTIFFModel as String] = deviceModel
        metadata[kCGImagePropertyTIFFDictionary as String] = tiff
        EyeDetectorDebug.log("Forced TIFF Make=Apple Model=\(deviceModel)", category: "META")

        var exif = dictionary(from: metadata[kCGImagePropertyExifDictionary as String])
        exif[kCGImagePropertyExifPixelXDimension as String] = cgImage.width
        exif[kCGImagePropertyExifPixelYDimension as String] = cgImage.height
        // Some viewers also surface LensMake / LensModel; keep Make/Model consistent via TIFF.
        if let lensModel = exif[kCGImagePropertyExifLensModel as String] {
            EyeDetectorDebug.log("EXIF LensModel present: \(lensModel)", category: "META")
        } else {
            EyeDetectorDebug.log("EXIF LensModel missing", category: "META")
        }
        metadata[kCGImagePropertyExifDictionary as String] = exif

        // Also set top-level convenience keys some readers check.
        metadata[kCGImagePropertyExifAuxDictionary as String] = dictionary(from: metadata[kCGImagePropertyExifAuxDictionary as String])

        EyeDetectorDebug.dumpMetadata(metadata, label: "METADATA DICT PASSED TO CGImageDestinationAddImage")

        CGImageDestinationAddImage(destination, cgImage, metadata as CFDictionary)
        guard CGImageDestinationFinalize(destination) else {
            EyeDetectorDebug.log("CGImageDestinationFinalize FAILED", category: "META")
            return nil
        }
        EyeDetectorDebug.log("CGImageDestinationFinalize OK bytes=\(data.length)", category: "META")
        return data as Data
    }

    private func dictionary(from value: Any?) -> [String: Any] {
        if let dict = value as? [String: Any] {
            return dict
        }
        if let cfDict = value as? NSDictionary {
            var result: [String: Any] = [:]
            for (key, obj) in cfDict {
                if let keyString = key as? String {
                    result[keyString] = obj
                }
            }
            return result
        }
        return [:]
    }

    /// Hardware identifier from `uname` (e.g. "iPhone16,2").
    private func currentDeviceIdentifier() -> String {
        var systemInfo = utsname()
        uname(&systemInfo)
        let identifier = withUnsafePointer(to: &systemInfo.machine) {
            $0.withMemoryRebound(to: CChar.self, capacity: 1) {
                String(cString: $0)
            }
        }
        // On Simulator, prefer the simulated device id when available.
        if identifier == "x86_64" || identifier == "arm64" || identifier == "i386",
           let simId = ProcessInfo.processInfo.environment["SIMULATOR_MODEL_IDENTIFIER"] {
            return simId
        }
        return identifier
    }

    /// Exact marketing iPhone model name (e.g. "iPhone 15 Pro"), falling back to hardware id.
    private func currentDeviceModelName() -> String {
        let identifier = currentDeviceIdentifier()

        let map: [String: String] = [
            // iPhone 18 family (Sep 2026)
            "iPhone19,2": "iPhone 18 Pro",
            "iPhone19,3": "iPhone 18 Pro Max", // US (SDX80M)
            "iPhone19,7": "iPhone 18 Pro Max", // Global (C2)
            "iPhone19,4": "iPhone Duo",
            // iPhone 17 family
            "iPhone18,1": "iPhone 17 Pro",
            "iPhone18,2": "iPhone 17 Pro Max",
            "iPhone18,3": "iPhone 17",
            "iPhone18,4": "iPhone Air",
            "iPhone18,5": "iPhone 17e",
            // iPhone 16 family
            "iPhone17,1": "iPhone 16 Pro",
            "iPhone17,2": "iPhone 16 Pro Max",
            "iPhone17,3": "iPhone 16",
            "iPhone17,4": "iPhone 16 Plus",
            "iPhone17,5": "iPhone 16e",
            // iPhone 15 family
            "iPhone16,1": "iPhone 15 Pro",
            "iPhone16,2": "iPhone 15 Pro Max",
            "iPhone15,4": "iPhone 15",
            "iPhone15,5": "iPhone 15 Plus",
            // iPhone 14 family
            "iPhone14,7": "iPhone 14",
            "iPhone14,8": "iPhone 14 Plus",
            "iPhone15,2": "iPhone 14 Pro",
            "iPhone15,3": "iPhone 14 Pro Max",
            // iPhone 13 family
            "iPhone14,5": "iPhone 13",
            "iPhone14,4": "iPhone 13 mini",
            "iPhone14,2": "iPhone 13 Pro",
            "iPhone14,3": "iPhone 13 Pro Max",
            // iPhone 12 family
            "iPhone13,2": "iPhone 12",
            "iPhone13,1": "iPhone 12 mini",
            "iPhone13,3": "iPhone 12 Pro",
            "iPhone13,4": "iPhone 12 Pro Max",
            // iPhone 11 / SE
            "iPhone12,1": "iPhone 11",
            "iPhone12,3": "iPhone 11 Pro",
            "iPhone12,5": "iPhone 11 Pro Max",
            "iPhone12,8": "iPhone SE (2nd generation)",
            "iPhone14,6": "iPhone SE (3rd generation)",
            // iPhone X / XR / XS
            "iPhone10,3": "iPhone X",
            "iPhone10,6": "iPhone X",
            "iPhone11,8": "iPhone XR",
            "iPhone11,2": "iPhone XS",
            "iPhone11,4": "iPhone XS Max",
            "iPhone11,6": "iPhone XS Max",
            // iPhone 8 / 8 Plus
            "iPhone10,1": "iPhone 8",
            "iPhone10,4": "iPhone 8",
            "iPhone10,2": "iPhone 8 Plus",
            "iPhone10,5": "iPhone 8 Plus",
            // iPhone 7 / 7 Plus
            "iPhone9,1": "iPhone 7",
            "iPhone9,3": "iPhone 7",
            "iPhone9,2": "iPhone 7 Plus",
            "iPhone9,4": "iPhone 7 Plus",
            // iPhone 6s / SE (1st)
            "iPhone8,1": "iPhone 6s",
            "iPhone8,2": "iPhone 6s Plus",
            "iPhone8,4": "iPhone SE (1st generation)",
            // iPhone 6
            "iPhone7,2": "iPhone 6",
            "iPhone7,1": "iPhone 6 Plus",
            // iPhone 5s / 5c / 5
            "iPhone6,1": "iPhone 5s",
            "iPhone6,2": "iPhone 5s",
            "iPhone5,3": "iPhone 5c",
            "iPhone5,4": "iPhone 5c",
            "iPhone5,1": "iPhone 5",
            "iPhone5,2": "iPhone 5",
            // iPhone 4S / 4
            "iPhone4,1": "iPhone 4S",
            "iPhone3,1": "iPhone 4",
            "iPhone3,2": "iPhone 4",
            "iPhone3,3": "iPhone 4",
            // iPhone 3GS / 3G / original
            "iPhone2,1": "iPhone 3GS",
            "iPhone1,2": "iPhone 3G",
            "iPhone1,1": "iPhone",
            // Simulator
            "i386": "Simulator",
            "x86_64": "Simulator",
            "arm64": "Simulator"
        ]

        return map[identifier] ?? identifier
    }
    
    // Estimate the distance from the camera to the face using a pinhole camera model.
    private func estimateDistance(from face: VNFaceObservation) -> CGFloat {
        let faceWidthNormalized = face.boundingBox.width
        let faceWidthPixels = faceWidthNormalized * view.bounds.width
        let actualFaceWidthCm: CGFloat = 16.0   // assumed average face width in cm
        let focalLengthPixels: CGFloat = 500.0    // rough focal length in pixels (adjust as needed)
        let distanceCm = (actualFaceWidthCm * focalLengthPixels) / faceWidthPixels
        return distanceCm
    }
    
    private func areEyesProperlySpaced(_ eyeResults: [VNRecognizedObjectObservation]) -> Bool {
        guard eyeResults.count == 2 else { return false }
        let eye1 = eyeResults[0]
        let eye2 = eyeResults[1]
        let center1 = CGPoint(x: eye1.boundingBox.midX, y: eye1.boundingBox.midY)
        let center2 = CGPoint(x: eye2.boundingBox.midX, y: eye2.boundingBox.midY)
        let dx = center1.x - center2.x
        let dy = center1.y - center2.y
        let distance = sqrt(dx * dx + dy * dy)
        let minDistance: CGFloat = 0.1
        let maxDistance: CGFloat = 0.5
        return distance >= minDistance && distance <= maxDistance
    }
    
    // MARK: - Video Mode (AVCaptureMovieFileOutput + 15/15 trim)
    
    private func resetVideoBufferState() {
        movieTriggerTime = nil
        movieStopAtTime = nil
        movieCaptureOriginPTS = .invalid
        videoOverlaySnapshot = nil
        videoPhotoEXIF = nil
        isHarvestingVideoCameraEXIF = false
        pendingStartMovieAfterEXIF = false
        if movieFileOutput?.isRecording == true {
            movieCancelOnStop = true
            movieFileOutput.stopRecording()
        } else if let url = movieRecordingURL {
            try? FileManager.default.removeItem(at: url)
            movieRecordingURL = nil
        }
    }
    
    private func startMovieRecordingIfNeeded() {
        guard isVideoMode, isFlashOn else { return }
        guard let movieFileOutput, !movieFileOutput.isRecording else { return }
        
        // Grab one still first so lens / focal EXIF are real before the movie starts.
        if videoPhotoEXIF == nil {
            pendingStartMovieAfterEXIF = true
            harvestVideoCameraEXIFFromStill()
            setVideoRecordingIndicatorVisible(false)
            return
        }
        pendingStartMovieAfterEXIF = false
        
        // Re-assert 4K@30 right before arming the movie writer.
        if let device = (captureSession.inputs.first as? AVCaptureDeviceInput)?.device {
            applyMaxResolution30FPS(on: device)
        }
        
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("eyedetector_movie_\(UUID().uuidString).mov")
        try? FileManager.default.removeItem(at: url)
        movieRecordingURL = url
        movieTriggerTime = nil
        movieStopAtTime = nil
        movieCaptureOriginPTS = .invalid
        movieCancelOnStop = false
        
        movieFileOutput.metadata = videoIdentityMetadataItems()
        
        if let connection = movieFileOutput.connection(with: .video) {
            if connection.isVideoMirroringSupported {
                connection.automaticallyAdjustsVideoMirroring = false
                connection.isVideoMirrored = (currentCameraPosition == .front)
            }
            if connection.isVideoOrientationSupported {
                connection.videoOrientation = .portrait
            }
        }
        
        movieFileOutput.startRecording(to: url, recordingDelegate: self)
        movieRecordWallStart = CFAbsoluteTimeGetCurrent()
        movieTriggerWallTime = 0
        movieStopRequestWallTime = 0
        movieOriginWallTime = 0
        videoTimingLogCounter = 0
        videoTimingLastLogWall = 0
        // Loader stays hidden during pre-roll; shown only at uncover trigger.
        setVideoRecordingIndicatorVisible(false)
        EyeDetectorDebug.log(
            "REC START wall=\(String(format: "%.3f", movieRecordWallStart)) pre=\(videoPreTriggerFrameCount)f/\(String(format: "%.3f", videoPreRollDuration.seconds))s post=\(videoPostTriggerFrameCount)f/\(String(format: "%.3f", videoPostRollDuration.seconds))s file=\(url.lastPathComponent)",
            category: "TIMING"
        )
        EyeDetectorDebug.log(
            "Started AVCaptureMovieFileOutput → \(url.lastPathComponent) model=\(currentDeviceModelName()) lens=\(videoPhotoEXIF?.lensModel ?? "?")",
            category: "VIDEO"
        )
    }
    
    /// Capture one photo only to read camera EXIF (lens, focal length). Not shown or saved.
    private func harvestVideoCameraEXIFFromStill() {
        guard isVideoMode, photoOutput != nil else {
            pendingStartMovieAfterEXIF = false
            return
        }
        guard !isHarvestingVideoCameraEXIF else { return }
        isHarvestingVideoCameraEXIF = true
        
        // Prefer JPEG so EXIF is fully written into the file (important on iPhone 15+).
        let settings: AVCapturePhotoSettings
        if photoOutput.availablePhotoCodecTypes.contains(.jpeg) {
            settings = AVCapturePhotoSettings(format: [AVVideoCodecKey: AVVideoCodecType.jpeg])
        } else {
            settings = AVCapturePhotoSettings()
        }
        settings.flashMode = .off
        if photoOutput.isHighResolutionCaptureEnabled {
            settings.isHighResolutionPhotoEnabled = true
        }
        if let photoOutputConnection = photoOutput.connection(with: .video) {
            if photoOutputConnection.isVideoMirroringSupported {
                photoOutputConnection.isVideoMirrored = (currentCameraPosition == .front)
            }
        }
        EyeDetectorDebug.log("Harvesting camera EXIF via one still for video metadata", category: "META")
        photoOutput.capturePhoto(with: settings, delegate: self)
    }
    
    private func imageMetadataProperties(from data: Data) -> [String: Any] {
        guard let source = CGImageSourceCreateWithData(data as CFData, nil) else { return [:] }
        return (CGImageSourceCopyPropertiesAtIndex(source, 0, nil) as? [String: Any]) ?? [:]
    }
    
    /// Fill missing EXIF/TIFF keys from a second dict (e.g. file bytes on iPhone 15+).
    private func mergePhotoMetadataDictionaries(_ primary: [String: Any], _ secondary: [String: Any]) -> [String: Any] {
        var out = primary
        let nestedKeys = [
            kCGImagePropertyExifDictionary as String,
            kCGImagePropertyTIFFDictionary as String,
            kCGImagePropertyExifAuxDictionary as String
        ]
        for (key, value) in secondary {
            if nestedKeys.contains(key) {
                var merged = dictionary(from: out[key])
                let extra = dictionary(from: value)
                for (innerKey, innerValue) in extra {
                    if merged[innerKey] == nil {
                        merged[innerKey] = innerValue
                    }
                }
                out[key] = merged
            } else if out[key] == nil {
                out[key] = value
            }
        }
        return out
    }
    
    private func finishVideoEXIFHarvest(with snapshot: VideoPhotoEXIFSnapshot?) {
        if let snapshot {
            videoPhotoEXIF = snapshot
        } else if videoPhotoEXIF == nil {
            // Always proceed with device aperture fallback so Make/Model + f-number still stamp.
            let device = (captureSession?.inputs.first as? AVCaptureDeviceInput)?.device
            let fNumber = device.flatMap { $0.lensAperture > 0 ? String(format: "%.2f", $0.lensAperture) : nil }
            videoPhotoEXIF = VideoPhotoEXIFSnapshot(
                lensModel: nil,
                lensMake: nil,
                focalLengthMm: nil,
                focalLength35mm: nil,
                digitalZoomRatio: nil,
                fNumber: fNumber,
                iso: nil,
                tiffMake: "Apple",
                tiffModel: currentDeviceModelName()
            )
        }
        if pendingStartMovieAfterEXIF {
            pendingStartMovieAfterEXIF = false
            DispatchQueue.main.async {
                self.startMovieRecordingIfNeeded()
            }
        } else if movieFileOutput?.isRecording == true {
            movieFileOutput.metadata = videoIdentityMetadataItems()
        }
    }
    
    private func applyHarvestedPhotoEXIF(_ metadata: [String: Any]) {
        let exif = dictionary(from: metadata[kCGImagePropertyExifDictionary as String])
        let tiff = dictionary(from: metadata[kCGImagePropertyTIFFDictionary as String])
        
        func stringValue(_ any: Any?) -> String? {
            if let s = any as? String, !s.isEmpty { return s }
            if let n = any as? NSNumber { return n.stringValue }
            if let arr = any as? [Any], let first = arr.first {
                return stringValue(first)
            }
            return nil
        }
        
        var lensModel = stringValue(exif[kCGImagePropertyExifLensModel as String])
        let lensMake = stringValue(exif[kCGImagePropertyExifLensMake as String])
        let focalMm = stringValue(exif[kCGImagePropertyExifFocalLength as String])
        let focal35Raw = stringValue(exif[kCGImagePropertyExifFocalLenIn35mmFilm as String])
        var fNumber = stringValue(exif[kCGImagePropertyExifFNumber as String])
        let iso = stringValue(exif[kCGImagePropertyExifISOSpeedRatings as String])
        let digitalZoom: Double? = {
            if let n = exif[kCGImagePropertyExifDigitalZoomRatio as String] as? NSNumber {
                return n.doubleValue
            }
            if let s = stringValue(exif[kCGImagePropertyExifDigitalZoomRatio as String]),
               let v = Double(s), v > 0 {
                return v
            }
            return nil
        }()
        
        // Device aperture is always real — fill if EXIF omitted it (common on 15+ deferred metadata).
        if fNumber == nil, let device = (captureSession?.inputs.first as? AVCaptureDeviceInput)?.device,
           device.lensAperture > 0 {
            fNumber = String(format: "%.2f", device.lensAperture)
        }
        
        let focal35: String?
        if let raw = focal35Raw {
            focal35 = raw.lowercased().contains("mm") ? raw : "\(raw)mm"
        } else {
            focal35 = nil
        }
        let focalMmFormatted: String?
        if let raw = focalMm {
            focalMmFormatted = raw.lowercased().contains("mm") ? raw : "\(raw)mm"
        } else {
            focalMmFormatted = nil
        }
        
        // Build Camera-style LensModel when Apple omitted the string but left mm + f-number.
        if lensModel == nil || lensModel?.isEmpty == true {
            let model = currentDeviceModelName()
            let side = (currentCameraPosition == .front) ? "front" : "back"
            if let focalMmFormatted, let fNumber {
                lensModel = "\(model) \(side) camera \(focalMmFormatted) f/\(fNumber)"
            }
        }
        
        let snapshot = VideoPhotoEXIFSnapshot(
            lensModel: lensModel,
            lensMake: lensMake,
            focalLengthMm: focalMmFormatted,
            focalLength35mm: focal35,
            digitalZoomRatio: digitalZoom,
            fNumber: fNumber,
            iso: iso,
            tiffMake: stringValue(tiff[kCGImagePropertyTIFFMake as String]) ?? "Apple",
            tiffModel: stringValue(tiff[kCGImagePropertyTIFFModel as String]) ?? currentDeviceModelName()
        )
        
        let video35 = resolvedFocalLength35mmInt(fromHarvest: snapshot)
        EyeDetectorDebug.log(
            "Harvested EXIF lens=\(lensModel ?? "nil") optical=\(focalMmFormatted ?? "nil") photoFocal35=\(focal35 ?? "nil") digitalZoom=\(digitalZoom.map { String(format: "%.2f", $0) } ?? "nil") → videoFocal35=\(video35.map { "\($0)mm" } ?? "nil") f/\(fNumber ?? "nil") ISO=\(iso ?? "nil")",
            category: "META"
        )
        finishVideoEXIFHarvest(with: snapshot)
    }
    
    private func stopMovieRecording(cancel: Bool) {
        movieCancelOnStop = cancel
        guard movieFileOutput?.isRecording == true else {
            if cancel, let url = movieRecordingURL {
                try? FileManager.default.removeItem(at: url)
                movieRecordingURL = nil
            }
            return
        }
        movieFileOutput.stopRecording()
    }
    
    private func beginVideoClipCapture(atMovieTime trigger: CMTime) {
        updateCaptureResult()
        guard movieFileOutput?.isRecording == true else {
            isCapturingImage = false
            setVideoRecordingIndicatorVisible(false)
            return
        }
        guard trigger.isValid, trigger >= videoPreRollDuration else {
            isCapturingImage = false
            setVideoRecordingIndicatorVisible(false)
            return
        }
        
        movieTriggerTime = trigger
        movieStopAtTime = CMTimeAdd(trigger, videoPostRollDuration)
        movieTriggerWallTime = CFAbsoluteTimeGetCurrent()
        let wallSinceStart = movieRecordWallStart > 0 ? movieTriggerWallTime - movieRecordWallStart : -1
        let wallSinceOrigin = movieOriginWallTime > 0 ? movieTriggerWallTime - movieOriginWallTime : -1
        let recorded = movieFileOutput.recordedDuration.seconds
        videoOverlaySnapshot = VideoOverlaySnapshot(
            actionText: detectedActionOverlayText(),
            patientName: textField?.text ?? "",
            deviceName: currentDeviceModelName(),
            triggerTimeInClip: videoPreRollDuration,
            clipDuration: CMTimeAdd(videoPreRollDuration, videoPostRollDuration)
        )
        EyeDetectorDebug.log(
            "TRIGGER movieT=\(String(format: "%.3f", trigger.seconds))s stopAt=\(String(format: "%.3f", movieStopAtTime!.seconds))s recorded=\(String(format: "%.3f", recorded))s wallSinceStart=\(String(format: "%.3f", wallSinceStart))s wallSinceOrigin=\(String(format: "%.3f", wallSinceOrigin))s Δ(wall-movie)=\(String(format: "%.3f", wallSinceStart - trigger.seconds))s #UNC=frame\(videoPreTriggerFrameCount + 1)",
            category: "TIMING"
        )
        EyeDetectorDebug.log(
            "Movie trigger locked to frame t=\(String(format: "%.3f", trigger.seconds))s; stop at \(String(format: "%.3f", movieStopAtTime!.seconds))s",
            category: "VIDEO"
        )
        // Loader starts at uncover: covers 30-frame post-roll + trim/export processing.
        setVideoRecordingIndicatorVisible(true)
    }
    
    // MARK: AVCaptureFileOutputRecordingDelegate
    
    func fileOutput(_ output: AVCaptureFileOutput, didStartRecordingTo fileURL: URL, from connections: [AVCaptureConnection]) {
        let wallLag = movieRecordWallStart > 0 ? CFAbsoluteTimeGetCurrent() - movieRecordWallStart : -1
        EyeDetectorDebug.log(
            "didStartRecording wallLag=\(String(format: "%.3f", wallLag))s file=\(fileURL.lastPathComponent)",
            category: "TIMING"
        )
        EyeDetectorDebug.log("Movie recording didStart \(fileURL.lastPathComponent)", category: "VIDEO")
    }
    
    func fileOutput(
        _ output: AVCaptureFileOutput,
        didFinishRecordingTo outputFileURL: URL,
        from connections: [AVCaptureConnection],
        error: Error?
    ) {
        let finishWall = CFAbsoluteTimeGetCurrent()
        let wallTotal = movieRecordWallStart > 0 ? finishWall - movieRecordWallStart : -1
        let wallSinceTrigger = movieTriggerWallTime > 0 ? finishWall - movieTriggerWallTime : -1
        let wallSinceStopReq = movieStopRequestWallTime > 0 ? finishWall - movieStopRequestWallTime : -1
        EyeDetectorDebug.log(
            "didFinish wallTotal=\(String(format: "%.3f", wallTotal))s wallSinceTrigger=\(String(format: "%.3f", wallSinceTrigger))s wallSinceStopReq=\(String(format: "%.3f", wallSinceStopReq))s triggerMovieT=\(movieTriggerTime.map { String(format: "%.3f", $0.seconds) } ?? "nil")s",
            category: "TIMING"
        )
        
        let cancelled = movieCancelOnStop || !isCapturingImage || movieTriggerTime == nil
        movieCancelOnStop = false
        movieStopAtTime = nil
        
        if let error {
            EyeDetectorDebug.log("Movie finish error: \(error)", category: "VIDEO")
        }
        
        if cancelled {
            try? FileManager.default.removeItem(at: outputFileURL)
            movieRecordingURL = nil
            movieTriggerTime = nil
            DispatchQueue.main.async {
                self.setVideoRecordingIndicatorVisible(false)
            }
            return
        }
        
        guard let trigger = movieTriggerTime else {
            try? FileManager.default.removeItem(at: outputFileURL)
            return
        }
        
        let startPTS = CMTimeMaximum(.zero, CMTimeSubtract(trigger, videoPreRollDuration))
        let endPTS = CMTimeAdd(trigger, videoPostRollDuration)
        // Uncover is the 16th frame (1-based): 15 pre frames, then trigger. Not the clip midpoint.
        let triggerInClip = videoPreRollDuration
        let duration = CMTimeSubtract(endPTS, startPTS)
        
        EyeDetectorDebug.log(
            "TRIM plan start=\(String(format: "%.3f", startPTS.seconds))s end=\(String(format: "%.3f", endPTS.seconds))s dur=\(String(format: "%.3f", duration.seconds))s #UNC@\(String(format: "%.3f", triggerInClip.seconds))s (frame \(videoPreTriggerFrameCount + 1)) triggerAbs=\(String(format: "%.3f", trigger.seconds))s",
            category: "TIMING"
        )
        
        let base = videoOverlaySnapshot
        let overlay = VideoOverlaySnapshot(
            actionText: base?.actionText ?? "None",
            patientName: base?.patientName ?? "",
            deviceName: base?.deviceName ?? currentDeviceModelName(),
            triggerTimeInClip: triggerInClip,
            clipDuration: duration
        )
        videoOverlaySnapshot = overlay
        movieTriggerTime = nil
        EyeDetectorDebug.log(
            "Clip trim start=\(String(format: "%.3f", startPTS.seconds))s end=\(String(format: "%.3f", endPTS.seconds))s #UNC at frame \(videoPreTriggerFrameCount + 1) t=\(String(format: "%.3f", triggerInClip.seconds))s (of \(String(format: "%.3f", duration.seconds))s)",
            category: "VIDEO"
        )
        
        DispatchQueue.main.async {
            // Keep loader visible through trim/remux; hide when preview is ready.
            self.isFlashOn = false
            self.flashView.alpha = 0.0
            self.captureModeLabel.text = "Capture: Off"
            if self.currentCameraPosition == .front {
                UIScreen.main.brightness = self.originalBrightness
            }
            EyeDetectorDebug.log("Post-roll done — loader stays for trim/export", category: "TIMING")
        }
        
        // One export pass for trim + labels/marker only (capture itself was already compressed by the system).
        trimAndOverlayClip(sourceURL: outputFileURL, start: startPTS, end: endPTS, overlay: overlay) { [weak self] finalURL in
            try? FileManager.default.removeItem(at: outputFileURL)
            DispatchQueue.main.async {
                guard let self else { return }
                self.movieRecordingURL = nil
                if let finalURL {
                    self.presentCapturedVideo(url: finalURL)
                } else {
                    self.isCapturingImage = false
                    self.setVideoRecordingIndicatorVisible(false)
                    self.showSaveAlert(title: "Video Failed", message: "Could not finish the clip.")
                }
            }
        }
    }
    
    private func trimAndOverlayClip(
        sourceURL: URL,
        start: CMTime,
        end: CMTime,
        overlay: VideoOverlaySnapshot?,
        completion: @escaping (URL?) -> Void
    ) {
        let asset = AVURLAsset(url: sourceURL)
        guard let sourceTrack = asset.tracks(withMediaType: .video).first else {
            completion(nil)
            return
        }
        
        let composition = AVMutableComposition()
        guard let compTrack = composition.addMutableTrack(withMediaType: .video, preferredTrackID: kCMPersistentTrackID_Invalid) else {
            completion(nil)
            return
        }
        
        let duration = CMTimeSubtract(end, start)
        guard duration.seconds > 0 else {
            completion(nil)
            return
        }
        
        do {
            try compTrack.insertTimeRange(CMTimeRange(start: start, duration: duration), of: sourceTrack, at: .zero)
        } catch {
            EyeDetectorDebug.log("trim insert failed: \(error)", category: "VIDEO")
            completion(nil)
            return
        }
        
        let transform = sourceTrack.preferredTransform
        let natural = sourceTrack.naturalSize
        let transformed = natural.applying(transform)
        let renderSize = CGSize(width: abs(transformed.width), height: abs(transformed.height))
        
        let videoComposition = AVMutableVideoComposition()
        videoComposition.renderSize = renderSize
        videoComposition.frameDuration = CMTime(value: 1, timescale: CMTimeScale(videoTargetFPS))
        
        let instruction = AVMutableVideoCompositionInstruction()
        instruction.timeRange = CMTimeRange(start: .zero, duration: duration)
        let layerInstruction = AVMutableVideoCompositionLayerInstruction(assetTrack: compTrack)
        layerInstruction.setTransform(transform, at: .zero)
        instruction.layerInstructions = [layerInstruction]
        videoComposition.instructions = [instruction]
        
        if let overlay {
            let parentLayer = CALayer()
            let videoLayer = CALayer()
            parentLayer.frame = CGRect(origin: .zero, size: renderSize)
            videoLayer.frame = parentLayer.bounds
            parentLayer.addSublayer(videoLayer)
            parentLayer.isGeometryFlipped = true
            let deviceBox = addOverlayTextLayers(to: parentLayer, size: renderSize, overlay: overlay)
            addTriggerFrameMarker(to: parentLayer, size: renderSize, overlay: overlay, besideDeviceBox: deviceBox)
            videoComposition.animationTool = AVVideoCompositionCoreAnimationTool(
                postProcessingAsVideoLayer: videoLayer,
                in: parentLayer
            )
        }
        
        let outURL = FileManager.default.temporaryDirectory.appendingPathComponent("eyedetector_clip_\(UUID().uuidString).mov")
        try? FileManager.default.removeItem(at: outURL)
        
        guard let exporter = AVAssetExportSession(asset: composition, presetName: AVAssetExportPresetHighestQuality) else {
            completion(nil)
            return
        }
        exporter.outputURL = outURL
        // QuickTime (.mov) — keep captured tags, and always force Make/Model like photo mode.
        exporter.outputFileType = .mov
        exporter.videoComposition = videoComposition
        let extracted = extractedMetadataItems(from: asset)
        exporter.metadata = mergeVideoMetadata(extracted: extracted, identity: videoIdentityMetadataItems())
        EyeDetectorDebug.log(
            "Export metadata: \(exporter.metadata?.count ?? 0) items (source=\(extracted.count) + identity Make/Model/Lens)",
            category: "META"
        )
        logMetadataItems(exporter.metadata ?? [], label: "METADATA WRITTEN TO EXPORT")
        exporter.exportAsynchronously {
            if exporter.status == .completed {
                EyeDetectorDebug.log("Exported clip \(outURL.lastPathComponent) duration=\(String(format: "%.2f", duration.seconds))s", category: "VIDEO")
                // Photos only reads lens/focal from the *video track*. Remux to stamp track-level tags.
                self.remuxAddingTrackCameraMetadata(from: outURL) { stampedURL in
                    if let stampedURL {
                        try? FileManager.default.removeItem(at: outURL)
                        self.logVideoFileMetadata(at: stampedURL, label: "POST-REMUX VIDEO METADATA (track lens)")
                        completion(stampedURL)
                    } else {
                        EyeDetectorDebug.log("Track-metadata remux failed — returning overlay export without track lens tags", category: "META")
                        self.logVideoFileMetadata(at: outURL, label: "POST-EXPORT VIDEO METADATA (no track remux)")
                        completion(outURL)
                    }
                }
            } else {
                EyeDetectorDebug.log("Export failed: \(String(describing: exporter.error))", category: "VIDEO")
                completion(nil)
            }
        }
    }
    
    /// Stamp lens/focal on the video track (what Photos Info reads). Passthrough first; H.264 re-encode if needed (iPhone 15+ HEVC).
    private func remuxAddingTrackCameraMetadata(from sourceURL: URL, completion: @escaping (URL?) -> Void) {
        remuxTrackMetadata(from: sourceURL, reencode: false) { [weak self] passthroughURL in
            if let passthroughURL {
                completion(passthroughURL)
                return
            }
            EyeDetectorDebug.log("Passthrough remux failed — retrying with H.264 re-encode for track metadata", category: "META")
            self?.remuxTrackMetadata(from: sourceURL, reencode: true, completion: completion)
        }
    }
    
    private func remuxTrackMetadata(from sourceURL: URL, reencode: Bool, completion: @escaping (URL?) -> Void) {
        let asset = AVURLAsset(url: sourceURL)
        guard let videoTrack = asset.tracks(withMediaType: .video).first else {
            completion(nil)
            return
        }
        
        let outURL = FileManager.default.temporaryDirectory.appendingPathComponent("eyedetector_meta_\(reencode ? "enc" : "copy")_\(UUID().uuidString).mov")
        try? FileManager.default.removeItem(at: outURL)
        
        do {
            let reader = try AVAssetReader(asset: asset)
            let writer = try AVAssetWriter(url: outURL, fileType: .mov)
            writer.metadata = videoFileLevelMetadataItems()
            
            let readerOutput: AVAssetReaderTrackOutput
            let writerInput: AVAssetWriterInput
            
            if reencode {
                let natural = videoTrack.naturalSize
                let width = max(2, Int(natural.width.rounded()))
                let height = max(2, Int(natural.height.rounded()))
                readerOutput = AVAssetReaderTrackOutput(
                    track: videoTrack,
                    outputSettings: [
                        kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange
                    ]
                )
                writerInput = AVAssetWriterInput(
                    mediaType: .video,
                    outputSettings: [
                        AVVideoCodecKey: AVVideoCodecType.h264,
                        AVVideoWidthKey: width,
                        AVVideoHeightKey: height,
                        AVVideoCompressionPropertiesKey: [
                            AVVideoAverageBitRateKey: 25_000_000,
                            AVVideoProfileLevelKey: AVVideoProfileLevelH264HighAutoLevel
                        ]
                    ]
                )
            } else {
                readerOutput = AVAssetReaderTrackOutput(track: videoTrack, outputSettings: nil)
                writerInput = AVAssetWriterInput(mediaType: .video, outputSettings: nil)
            }
            
            readerOutput.alwaysCopiesSampleData = false
            guard reader.canAdd(readerOutput) else {
                completion(nil)
                return
            }
            reader.add(readerOutput)
            
            writerInput.expectsMediaDataInRealTime = false
            writerInput.transform = videoTrack.preferredTransform
            writerInput.metadata = videoTrackLevelCameraMetadataItems()
            guard writer.canAdd(writerInput) else {
                completion(nil)
                return
            }
            writer.add(writerInput)
            
            guard writer.startWriting() else {
                EyeDetectorDebug.log("Remux writer start failed (reencode=\(reencode)): \(String(describing: writer.error))", category: "META")
                completion(nil)
                return
            }
            guard reader.startReading() else {
                EyeDetectorDebug.log("Remux reader start failed (reencode=\(reencode)): \(String(describing: reader.error))", category: "META")
                writer.cancelWriting()
                completion(nil)
                return
            }
            writer.startSession(atSourceTime: .zero)
            
            let queue = DispatchQueue(label: "com.eyedetector.metaRemux.\(reencode ? "enc" : "copy")")
            writerInput.requestMediaDataWhenReady(on: queue) {
                while writerInput.isReadyForMoreMediaData {
                    if let sample = readerOutput.copyNextSampleBuffer() {
                        if !writerInput.append(sample) {
                            EyeDetectorDebug.log("Remux append failed (reencode=\(reencode)): \(String(describing: writer.error))", category: "META")
                            writerInput.markAsFinished()
                            writer.cancelWriting()
                            completion(nil)
                            return
                        }
                    } else {
                        writerInput.markAsFinished()
                        writer.finishWriting {
                            if writer.status == .completed {
                                EyeDetectorDebug.log(
                                    "Remux OK reencode=\(reencode) → \(outURL.lastPathComponent)",
                                    category: "META"
                                )
                                completion(outURL)
                            } else {
                                EyeDetectorDebug.log("Remux finish failed (reencode=\(reencode)): \(String(describing: writer.error))", category: "META")
                                completion(nil)
                            }
                        }
                        return
                    }
                }
            }
        } catch {
            EyeDetectorDebug.log("Remux setup error (reencode=\(reencode)): \(error)", category: "META")
            completion(nil)
        }
    }
    
    /// File-level Make/Model (Photos camera section).
    private func videoFileLevelMetadataItems() -> [AVMetadataItem] {
        let deviceModel = currentDeviceModelName()
        func utf8(_ identifier: AVMetadataIdentifier, _ value: String) -> AVMetadataItem {
            let meta = AVMutableMetadataItem()
            meta.identifier = identifier
            meta.value = value as NSString
            meta.dataType = kCMMetadataBaseDataType_UTF8 as String
            return meta.copy() as! AVMetadataItem
        }
        return [
            utf8(.commonIdentifierMake, "Apple"),
            utf8(.commonIdentifierModel, deviceModel),
            utf8(.quickTimeMetadataMake, "Apple"),
            utf8(.quickTimeMetadataModel, deviceModel)
        ]
    }
    
    /// Track-level camera tags — required for Photos “Lens” / focal length line.
    private func videoTrackLevelCameraMetadataItems() -> [AVMetadataItem] {
        let exif = videoPhotoEXIF
        let lensModel = resolvedLensModelString()
        
        func utf8Key(_ key: String, _ value: String) -> AVMetadataItem {
            let meta = AVMutableMetadataItem()
            meta.keySpace = .quickTimeMetadata
            meta.key = key as NSString
            meta.value = value as NSString
            meta.dataType = kCMMetadataBaseDataType_UTF8 as String
            return meta.copy() as! AVMetadataItem
        }
        
        func int32Key(_ key: String, _ value: Int32) -> AVMetadataItem {
            let meta = AVMutableMetadataItem()
            meta.keySpace = .quickTimeMetadata
            meta.key = key as NSString
            meta.value = NSNumber(value: value)
            meta.dataType = kCMMetadataBaseDataType_SInt32 as String
            return meta.copy() as! AVMetadataItem
        }
        
        var items: [AVMetadataItem] = []
        if !lensModel.isEmpty {
            // Exact key Photos / Camera use on the video track.
            items.append(utf8Key("com.apple.quicktime.camera.lens_model", lensModel))
        }
        
        // Camera app stores 35mm equiv as int32 under the dotted key name.
        if let focal35Int = resolvedFocalLength35mmInt() {
            items.append(int32Key("com.apple.quicktime.camera.focal_length.35mm_equivalent", focal35Int))
            items.append(utf8Key("com.apple.quicktime.camera.focal_length.35mm_equivalent", "\(focal35Int)mm"))
        }
        // Optical focal length from the silent still (e.g. 2.69mm).
        if let focalMm = exif?.focalLengthMm, !focalMm.isEmpty {
            items.append(utf8Key("com.apple.quicktime.camera.focal_length", focalMm))
        }
        
        if let fNumber = exif?.fNumber, !fNumber.isEmpty {
            items.append(utf8Key("com.apple.quicktime.camera.lens_iris_fnumber", fNumber))
        }
        if let iso = exif?.iso, !iso.isEmpty {
            items.append(utf8Key("com.apple.quicktime.camera.iso_speed_rating", iso))
        }
        
        EyeDetectorDebug.log(
            "Track camera META lens=\(lensModel) focal=\(exif?.focalLengthMm ?? "nil") focal35=\(resolvedFocalLength35mmInt().map(String.init) ?? "nil") harvested=\(exif != nil)",
            category: "META"
        )
        logMetadataItems(items, label: "TRACK-LEVEL CAMERA METADATA TO WRITE")
        return items
    }
    
    /// Prefer EXIF LensModel; else build Camera-style string from real EXIF focal + f-number.
    private func resolvedLensModelString() -> String {
        if let lens = videoPhotoEXIF?.lensModel, !lens.isEmpty {
            return lens
        }
        let model = currentDeviceModelName()
        let device = (captureSession?.inputs.first as? AVCaptureDeviceInput)?.device
        let position = device?.position ?? currentCameraPosition
        let side = (position == .front) ? "front" : "back"
        
        let focal = videoPhotoEXIF?.focalLengthMm
        let fNumber = videoPhotoEXIF?.fNumber
            ?? (device.flatMap { $0.lensAperture > 0 ? String(format: "%.2f", $0.lensAperture) : nil })
        
        if let focal, let fNumber {
            return "\(model) \(side) camera \(focal) f/\(fNumber)"
        }
        if let fNumber {
            return "\(model) \(side) camera f/\(fNumber)"
        }
        return "\(model) \(side) camera"
    }
    
    private func resolvedFocalLength35mmInt() -> Int32? {
        resolvedFocalLength35mmInt(fromHarvest: videoPhotoEXIF)
    }
    
    /// 35mm equivalent for the *video* (what Photos should show).
    /// Photo EXIF FocalLenIn35mmFilm includes digital zoom (app uses 1.5x) → e.g. 38mm.
    /// Native front lens / Photos video line is ~23mm — prefer active-format FOV at 1x.
    private func resolvedFocalLength35mmInt(fromHarvest harvest: VideoPhotoEXIFSnapshot?) -> Int32? {
        if let fromFOV = focalLength35mmFromActiveVideoFormat(includeZoom: false) {
            return fromFOV
        }
        // Fallback: undo digital zoom on the harvest still's 35mm tag.
        if let raw = harvest?.focalLength35mm {
            let digits = raw.filter { $0.isNumber || $0 == "." }
            if let value = Double(digits), value > 0 {
                let zoom = max(1.0, harvest?.digitalZoomRatio ?? 1.0)
                return Int32((value / zoom).rounded())
            }
        }
        return nil
    }
    
    /// Convert active format horizontal FOV → 35mm-equivalent (full-frame width 36mm).
    private func focalLength35mmFromActiveVideoFormat(includeZoom: Bool) -> Int32? {
        guard let device = (captureSession?.inputs.first as? AVCaptureDeviceInput)?.device else { return nil }
        let fov = Double(device.activeFormat.videoFieldOfView)
        guard fov > 1, fov < 179 else { return nil }
        let halfRad = fov * .pi / 360.0
        var f35 = 36.0 / (2.0 * tan(halfRad))
        if includeZoom {
            f35 *= Double(max(device.videoZoomFactor, 1))
        }
        guard f35 > 1, f35 < 500 else { return nil }
        return Int32(f35.rounded())
    }
    
    /// Combined file + identity tags for MovieFileOutput / export session (asset-level).
    private func videoIdentityMetadataItems() -> [AVMetadataItem] {
        videoFileLevelMetadataItems() + videoTrackLevelCameraMetadataItems()
    }
    
    /// Marketing lens label from live camera (model + front/back + real aperture).
    private func currentLensModelDescription() -> String {
        resolvedLensModelString()
    }
    
    private func mergeVideoMetadata(extracted: [AVMetadataItem], identity: [AVMetadataItem]) -> [AVMetadataItem] {
        let identityKeys = Set(identity.map { metadataItemDebugKey($0) })
        let preserved = extracted.filter { !identityKeys.contains(metadataItemDebugKey($0)) }
        return preserved + identity
    }
    
    /// Collect real metadata written by AVCaptureMovieFileOutput (asset + video track).
    private func extractedMetadataItems(from asset: AVAsset) -> [AVMetadataItem] {
        var items: [AVMetadataItem] = []
        items.append(contentsOf: asset.metadata)
        items.append(contentsOf: asset.commonMetadata)
        for track in asset.tracks {
            items.append(contentsOf: track.metadata)
        }
        // Deduplicate by identifier+value string when possible.
        var seen = Set<String>()
        var unique: [AVMetadataItem] = []
        for item in items {
            let key = metadataItemDebugKey(item)
            let val: String
            if let s = item.stringValue {
                val = s
            } else if let v = item.value {
                val = String(describing: v)
            } else {
                val = ""
            }
            let dedupe = "\(key)=\(val)"
            if seen.insert(dedupe).inserted {
                unique.append(item)
            }
        }
        return unique
    }
    
    private func metadataItemDebugKey(_ item: AVMetadataItem) -> String {
        if let id = item.identifier?.rawValue {
            return id
        }
        let space = item.keySpace?.rawValue ?? "?"
        if let key = item.key as? String {
            return "\(space):\(key)"
        }
        if let key = item.key as? NSString {
            return "\(space):\(key as String)"
        }
        return "\(space):\(String(describing: item.key))"
    }
    
    private func logMetadataItems(_ items: [AVMetadataItem], label: String) {
        EyeDetectorDebug.log("===== \(label) count=\(items.count) =====", category: "META")
        for item in items {
            EyeDetectorDebug.log(
                "meta \(metadataItemDebugKey(item)) = \(item.stringValue ?? String(describing: item.value))",
                category: "META"
            )
        }
        EyeDetectorDebug.log("===== END \(label) =====", category: "META")
    }
    
    private func logVideoFileMetadata(at url: URL, label: String) {
        let asset = AVURLAsset(url: url)
        logMetadataItems(extractedMetadataItems(from: asset), label: label)
        if let track = asset.tracks(withMediaType: .video).first {
            let dims = track.naturalSize.applying(track.preferredTransform)
            EyeDetectorDebug.log(
                "video track \(Int(abs(dims.width)))x\(Int(abs(dims.height))) nominalFPS=\(String(format: "%.2f", track.nominalFrameRate))",
                category: "META"
            )
        }
    }
    
    private func addOverlayTextLayers(to parent: CALayer, size: CGSize, overlay: VideoOverlaySnapshot) -> CGRect {
        let fontSize = max(36, min(size.width, size.height) * 0.04)
        let padH = fontSize * 0.25
        let padV = fontSize * 0.12
        let topY = fontSize * 0.2
        let leftX = fontSize * 0.2
        let lineGap = fontSize * 1.35
        
        @discardableResult
        func makeLabel(_ text: String, x: CGFloat, y: CGFloat) -> CGRect {
            guard !text.isEmpty else { return .zero }
            let font = UIFont.boldSystemFont(ofSize: fontSize)
            let attrs: [NSAttributedString.Key: Any] = [.font: font]
            let textSize = (text as NSString).size(withAttributes: attrs)
            let box = CALayer()
            box.backgroundColor = UIColor.white.cgColor
            box.cornerRadius = 16
            let frame = CGRect(
                x: x,
                y: y,
                width: ceil(textSize.width) + padH * 2,
                height: ceil(textSize.height) + padV * 2
            )
            box.frame = frame
            let textLayer = CATextLayer()
            textLayer.string = text
            textLayer.font = font
            textLayer.fontSize = fontSize
            textLayer.foregroundColor = UIColor.red.cgColor
            textLayer.contentsScale = UIScreen.main.scale
            textLayer.alignmentMode = .left
            textLayer.frame = CGRect(
                x: padH,
                y: padV,
                width: ceil(textSize.width),
                height: ceil(textSize.height)
            )
            box.addSublayer(textLayer)
            parent.addSublayer(box)
            return frame
        }
        
        makeLabel(overlay.actionText, x: size.width / 2, y: topY)
        makeLabel(overlay.patientName, x: leftX, y: topY)
        let deviceBox = makeLabel(overlay.deviceName, x: leftX, y: topY + lineGap)
        return deviceBox
    }
    
    /// "#UNC" on the uncover frame only — always the 16th frame (15 pre + trigger), not the clip midpoint.
    private func addTriggerFrameMarker(to parent: CALayer, size: CGSize, overlay: VideoOverlaySnapshot, besideDeviceBox deviceBox: CGRect) {
        let frameDuration = 1.0 / videoTargetFPS
        // Clip length = 15 pre + 30 post @ 30fps → 45 frames. Uncover is frame 16 (not midpoint).
        let totalFrames = videoPreTriggerFrameCount + videoPostTriggerFrameCount
        let clipDuration = max(frameDuration, Double(totalFrames) / videoTargetFPS)
        // Frame 16 (1-based) = index 15 = exactly the pre-roll boundary.
        let uncoverFrameIndex = videoPreTriggerFrameCount
        let t0 = Double(uncoverFrameIndex) * frameDuration
        let t1 = min(clipDuration, t0 + frameDuration)
        let k0 = t0 / clipDuration
        let k1 = max(k0, t1 / clipDuration)
        
        let fontSize = max(36, min(size.width, size.height) * 0.04)
        let padH = fontSize * 0.25
        let padV = fontSize * 0.12
        let gap = fontSize * 0.2
        let labelText = "#UNC"
        let font = UIFont.boldSystemFont(ofSize: fontSize)
        let textSize = (labelText as NSString).size(withAttributes: [.font: font])
        
        let box = CALayer()
        box.backgroundColor = UIColor.white.cgColor
        box.cornerRadius = 16
        let x: CGFloat
        if deviceBox.width > 0 {
            x = deviceBox.maxX + gap
        } else {
            x = fontSize * 0.2
        }
        let y = deviceBox.width > 0 ? deviceBox.origin.y : (fontSize * 0.2 + fontSize * 1.35)
        box.frame = CGRect(
            x: x,
            y: y,
            width: ceil(textSize.width) + padH * 2,
            height: ceil(textSize.height) + padV * 2
        )
        box.opacity = 0
        
        let textLayer = CATextLayer()
        textLayer.string = labelText
        textLayer.font = font
        textLayer.fontSize = fontSize
        textLayer.foregroundColor = UIColor.red.cgColor
        textLayer.contentsScale = UIScreen.main.scale
        textLayer.alignmentMode = .left
        textLayer.frame = CGRect(
            x: padH,
            y: padV,
            width: ceil(textSize.width),
            height: ceil(textSize.height)
        )
        box.addSublayer(textLayer)
        parent.addSublayer(box)
        
        // Discrete keyframes over the full clip — reliable with AVVideoCompositionCoreAnimationTool.
        let anim = CAKeyframeAnimation(keyPath: "opacity")
        anim.values = [0, 0, 1, 0, 0]
        anim.keyTimes = [0, k0, k0, k1, 1] as [NSNumber]
        anim.calculationMode = .discrete
        anim.beginTime = AVCoreAnimationBeginTimeAtZero
        anim.duration = clipDuration
        anim.fillMode = .forwards
        anim.isRemovedOnCompletion = false
        box.add(anim, forKey: "uncFlash")
        
        EyeDetectorDebug.log(
            "#UNC marker at frame \(uncoverFrameIndex + 1)/\(totalFrames) t0=\(String(format: "%.3f", t0))s t1=\(String(format: "%.3f", t1))s clipDur=\(String(format: "%.3f", clipDuration))s (not midpoint)",
            category: "TIMING"
        )
        EyeDetectorDebug.log(
            "#UNC marker at frame \(uncoverFrameIndex + 1)/\(totalFrames) t0=\(String(format: "%.3f", t0))s (not midpoint)",
            category: "VIDEO"
        )
    }
    
    private func presentCapturedVideo(url: URL) {
        // Process owns the timeline: dismiss loader instantly, show video — never wait on animation.
        dismissVideoRecordingLoader()
        showCapturedVideoPreview(url: url)
    }
    
    private func showCapturedVideoPreview(url: URL) {
        capturedVideoURL = url
        hasSavedCurrentPhoto = false
        isFlashOn = false
        flashView.alpha = 0.0
        if currentCameraPosition == .front {
            UIScreen.main.brightness = originalBrightness
        }
        
        captureSession.stopRunning()
        detectionLayer.isHidden = true
        captureButton.isHidden = true
        switchCameraButton.isHidden = true
        mediaModeControl.isHidden = true
        capturedImageView.isHidden = true
        retakeButton.isHidden = false
        saveButton.isHidden = false
        
        teardownVideoPreview()
        let player = AVPlayer(url: url)
        let layer = AVPlayerLayer(player: player)
        layer.frame = view.bounds
        layer.videoGravity = .resizeAspect
        view.layer.addSublayer(layer)
        videoPreviewPlayer = player
        videoPreviewLayer = layer
        view.bringSubviewToFront(retakeButton)
        view.bringSubviewToFront(saveButton)
        player.play()
        
        NotificationCenter.default.addObserver(
            self,
            selector: #selector(loopVideoPreview),
            name: .AVPlayerItemDidPlayToEndTime,
            object: player.currentItem
        )
        
        updateCaptureResult()
        let selectedSegmentText = radioButtonGroup.titleForSegment(at: radioButtonGroup.selectedSegmentIndex) ?? ""
        if selectedSegmentText != captureResult {
            showAlert(selected: selectedSegmentText, result: captureResult)
        }
        oneEyeLeftCount = 0
        oneEyeRightCount = 0
        lastCoveredUncoveredEye = nil
        leftEyeCountLabel.text = "Right Eye: 0"
        rightEyeCountLabel.text = "Left Eye: 0"
        shouldCountEyes = false
        captureModeLabel.text = "Capture: Off"
        isCapturingImage = true
    }
    
    @objc private func loopVideoPreview() {
        videoPreviewPlayer?.seek(to: .zero)
        videoPreviewPlayer?.play()
    }
    
    private func teardownVideoPreview() {
        if let item = videoPreviewPlayer?.currentItem {
            NotificationCenter.default.removeObserver(self, name: .AVPlayerItemDidPlayToEndTime, object: item)
        }
        videoPreviewPlayer?.pause()
        videoPreviewLayer?.removeFromSuperlayer()
        videoPreviewPlayer = nil
        videoPreviewLayer = nil
    }
}


extension CGPoint {
    func distance(to point: CGPoint) -> CGFloat {
        return sqrt(pow(x - point.x, 2) + pow(y - point.y, 2))
    }
}
