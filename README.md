# current_vis

GUI fuer Signal-Visualisierung, Lock-in-Demodulation und eine integrierte
Modulationsfrequenz-Suche mit AWG und Tektronix-MDO-Oszilloskop.

Standardformat fuer Laden und Speichern ist jetzt HDF5 (`.h5` / `.hdf5`). Tektronix-Waveforms (`.wfm`) koennen direkt geladen werden. CSV/TXT kann weiterhin geladen werden, ist aber nur noch ein Legacy-Importpfad.

## Setup

```powershell
python -m pip install -r requirements.txt
```

Hinweis fuer Oszilloskopzugriff:
- `pyvisa` ist in `requirements.txt` enthalten.
- `pyvisa-py` ist als softwarebasiertes VISA-Backend enthalten; NI-VISA kann
  weiterhin verwendet werden.
- Fuer HDF5-Dateien wird `h5py` verwendet.
- Tektronix-WFM-Dateien werden mit `tm_data_types` als kalibrierte Zeit- und Spannungswerte importiert.

## Start

```powershell
python signal_visualization_app_main.py
```

## Saved GUI configuration

When the GUI closes, its settings are saved automatically to
`%LOCALAPPDATA%/SignalVisualizationApp/last_config.json`. This includes VISA
resources, COM ports and serial settings, acquisition parameters, TEC sine/DC
sweeps, PID gains, output folders, filters and recording plot selections.
Waveforms and live measurement results are saved separately by the recording
functions.

Use **File → Load last configuration** to restore the previous session, or
**Load configuration…** / **Save configuration as…** for named JSON profiles.
Loading is optional: startup uses the defaults. Loading only restores controls;
it never enables an output or starts a measurement. Stop active instrument work
and analysis before loading a profile. Configurations are validated before
applying, and files are replaced only after a complete successful write.
`SIGNAL_VISUALIZATION_CONFIG` can override the automatic-save path.

## TEC207L dual-channel controller

The **TEC207L** tab integrates the serial driver and control algorithms from
`TecController.zip` into the existing Qt interface. Select the adapter COM port
and baud rate, then **Connect**. The supplied project's USB-TTL default is
**38400 baud, 8N1**; 9600 and other rates are selectable for other interfaces.
Connecting reads the model, firmware and both channels' actual settings.

Select **CH1** or **CH2** for independent setpoint, output mode/limit, sensor
(NTC/PT coefficients and model), and PID controls. Apply buttons write settings;
periodic readings do not overwrite drafts. The live view shows temperatures,
setpoints, current, sensor resistance and output state for both channels.
The monitoring interval is configurable under **Connection timing**; actual
sampling also includes serial transaction time.

Open **Device settings** and click **Read settings** to load the controller's
registers. Each **Apply** button writes one register and verifies its readback.
The UART (TTL) and RS-485 baud controls change the rates stored on the TEC207L.
**PC baud** in the connection sidebar selects the rate used by the COM port.
Both outputs must be off for device-wide changes. If a baud write changes the
active link, the app verifies the new rate and updates **PC baud**.

For sine and DC offset sweeps, **Temperature ramp rate** (`SPEED`) shows the
firmware-scaled value in °C/s. Zero removes the device ramp limit. The pane also
offers the cooling/heating ratio (`CHRATIO`), PWM output frequency (`FPWM`),
and channel control mode (`CONTMODE`). **Read CH1 diagnostics** or **Read CH2 diagnostics**
shows the setpoint, sensor readings, signed output voltage, output ceiling, and
the controller's internal temperature and decoded fault word. See the
[SenseFuture communication protocol, sections 3.3 and 3.5](https://cdn.shoplazza.com/e3c6c40e425cb9716eaffabc003f4a63.pdf).

The **Max output** controls at the top are separate for CH1 and CH2, so different
TEC elements can use different ceilings. Each accepts **0–90 % Vin** (percentage
of that channel's input/supply voltage), as defined by the manufacturer's
[LIMITED register](https://img.staticdj.com/3534f43b684aba758e37f8365a41ea83.pdf)
(section 3.3.1). This is a voltage ceiling, not an electrical power limit in watts.
**Apply limit** writes and reads back only that channel's ceiling without enabling
its output; **Device limit** shows the latest hardware value separately from the
editable draft. Connecting reads existing limits without writing defaults.
Manual output enable, temperature programs, step tests and both PID tuning methods
apply and verify the selected channel's limit before enabling. A failed limit
write/readback attempts to turn off only that channel and reports the failure.
Limits remain in effect after a program finishes or is stopped. They are included
in configuration profiles, and mouse-wheel gestures cannot change them.

Advanced sections start collapsed and parameter editors use the application's
mouse-wheel protection. Each channel supports:

- **Temperature range sweep**: minimum, maximum, increment, dwell and repeat count
  (default N=1). Each target is held for the configured dwell after its write.
- **Sine / DC offset sweep**: center, AC amplitude (including zero), frequency,
  update interval and cycle count. Enable **Sweep DC offset** to enter a separate
  minimum, maximum, increment, dwell and repeat count. Sine phase follows elapsed
  wall-clock time. The frequency field adjusts to allow at least 20 setpoint
  scheduled updates per nonzero AC cycle. The minimum interval accounts for
  PC baud, the median of up to six recent idle target reads, and 5 ms of margin.
  At 460800 baud with fast replies, 10 ms allows a 5 Hz setpoint sine. Hover
  over **Update interval** for the current minimum. Running programs keep their
  timing and report missed updates in channel status. The separate monitoring
  poll interval and the thermal response of the hardware are independent.
  During the DC sweep, the shorter of the update interval and dwell sets the cadence.
- **PID / auto-tuning**: manual PID, the controller's own AUTOPID routine, and
  the standalone project's Ziegler-Nichols oscillation search at the current
  hardware setpoint. Ziegler-Nichols temporarily selects cool/heat and P-only
  control; it enables the output as part of tuning.
- **Step response test**: configurable target list, tolerance, continuous hold
  interval and per-step timeout, with a results table and automatic CSV export.

**Sweep waveform** offers **Oscilloscope**, **DMM** and **DMM + Oscilloscope**. Open
**Instrument settings** to choose a VISA resource and channel or configure a
Keithley 2000 over RS-232. The dialog can copy settings from **Time** or
**TEC sine**. Choose a COM port separate from the TEC207L.

Use **Start logging** for an independent session or check **Log with DC sweep**
before starting a sine DC offset sweep. An automatically started logger stops
with its sweep. A logging failure stops the associated automatic sweep.
The sidebar's **Data logging / export** folder receives a timestamped peak CSV,
including the active DC offset and latest measured temperature when available.
Scope recordings also save one HDF5 file per capture. DMM recordings save a
second CSV with every reading at its original timestamp.

For simultaneous recording choose **DMM + Oscilloscope** and configure both
tabs under **Instrument settings**. The meter runs independently while the
scope transfers waveforms. The upper plot shows the DMM waveform. The lower
plot compares the slow DMM peak and the scope's 50 Hz peak against elapsed
seconds. The scope peak is a sine fit after filtering at 45–55 Hz.

The combined `*_dmm_scope_peaks_*.csv` includes one event per DMM reading,
rolling DMM fit, selected TEC channel poll and scope capture. Filter **source**
to **Oscilloscope** for one row per waveform with the preceding DMM reading,
available AC peak, measured temperature, DC offset and HDF5 filename.
**DMM_age_s** gives the time from the matched reading to the scope event.
**unit** applies to DMM values and **scope_unit** to **50Hz_peak**.
Rows are written as results arrive. Sort by **elapsed_s** for time order.
The host timestamps the stopped scope record before transfer and timestamps
meter readings on receipt. This is software alignment without a common
hardware trigger. Use **Wait for a fresh trigger** to require a new scope record.

The serial DMM polls at most 10 times/s. Use **DC voltage** for a voltage
waveform, allow more than a full modulation period per DC step and use the
scope for the 50 Hz band. DMM filtering uses a rolling window with small
timing variations interpolated onto a regular grid. A DC step or a long gap
starts a new window. Unavailable peaks are left blank in the CSV.

In oscilloscope mode, when the local logger is idle, the view also follows the
primary waveform from **Time** even if Time logging plot updates are disabled.
Toggle the unfiltered waveform, the band-pass at the selected
TEC channel's sine frequency (±10%), and the 45–55 Hz band-pass independently.
Peak amplitudes come from sine fits to the filtered scope signal in its original
units. The lower plot tracks peaks by capture number. Changing the TEC channel,
frequency or scope source resets the trend. Loaded files provide a preview.
Each capture must span at least one full period of the selected frequency.
For example, 50 mHz needs at least 20 s, and the 50 Hz band needs more than
110 samples/s. If only one band is measurable, the other shows a dash.

**Ziegler-Nichols settings** is a separate, initially collapsed section for each
channel. Defaults are P=2000 through P=200000, 30 seconds settling and 600 seconds
observation **per gain**, a 0.5-second sample interval, 0.005 °C reversal threshold,
minimum period 5 seconds and maximum deviation from the target of ±5 °C. A full
unsuccessful default search can take almost two hours; Stop remains available.
Set the observation time long enough for at least four expected thermal cycles.
Actual sample timestamps include serial communication and contention with CH1.

The search detects local temperature peaks/troughs rather than requiring target
crossings: P-only control can have a steady offset. It requires three full periods
with consistent period and amplitude, adequate sampling and measurable reversals.
Decaying transients and predominantly output-clipped cycles cannot identify a
usable Ziegler-Nichols ultimate gain. A limited-output thermal system may never
reach such a gain; no PID is applied merely to make the search succeed.

The channel's Max output limit is never raised by the search. It is checked
before each gain change and every five seconds during the temperature readings.
Limit changes, excessive temperature deviation, disabled output or a changed
setpoint stop tuning. A lower limit observed during a run is preserved during
cleanup. Failed or cancelled searches restore the old PID/setpoint/output mode
with the affected output OFF, and report cleanup failures. The other channel is
not reconfigured. Successful tuning keeps the configured output ceiling and
uses the normal automatic-output checkbox to decide whether to switch OFF.

The controller must use **independent-channel mode (CONTMODE=0)**; modes 2/3 make
CH2 follow CH1, so changing CH2 PID would not identify its own loop. Active device
AUTOPID is also rejected before starting the PC gain search. Shared controller
mode is read, never changed automatically. These registers and the read-only
PWMDUTY diagnostic are described in the manufacturer's
[Communication Protocol, sections 3.3.6, 3.3.12 and 3.4.4](https://cnres.appracle.com/3534f43b684aba758e37f8365a41ea83.pdf).
PWMDUTY is used to flag output-limited trials, not to infer electrical watts. If
the firmware does not support that optional diagnostic, the trace records it as
unavailable and the hardware LIMITED ceiling is still monitored.

Every GUI ZN attempt creates `autopid_chN_*.csv` in the selected log folder and
a matching `.json` diagnostic summary, including failed and cancelled attempts.
The CSV contains actual timestamps, gain, phase, target/measured temperature,
verified output limit, current and last output-percentage reading. Electrical
diagnostics refresh at five-second intervals. The JSON includes settings,
progress messages, per-gain cycle measurements and the failure reason. The
progress and errors identify missing cycles, noise, decaying amplitude, output
limiting, coupled channels and exhausted gain search separately. Start logging
both channels as well if thermal interaction between the TEC elements is suspected.

Both channels can run programs independently. **Stop selected channel program**
stops the selected job; **All outputs OFF** stops both jobs and disables both
outputs. **Output ON at start / OFF after job** is checked by default and OFF
is verified after completion, cancellation or failure. Range/sine and step tests
restore their previous setpoint. Disconnect or closing requests cancellation
and waits for job cleanup before releasing the serial port; close again after
cleanup, consistent with the other instrument tabs.

**Data logging / export** writes every background sample from both channels to
a timestamped CSV with per-channel temperature, setpoint, current, resistance
and output state. Logging must be started explicitly and continues independently
of a temperature program. Existing files are never overwritten. Load these CSVs
through the normal file importer to select metrics using the existing checkbox
interface. **Export history CSV** exports the in-memory history (last 10,000
samples per channel); continuous logging has no such sample limit. Channel drafts,
ports, sweep parameters and display settings are included in GUI configuration
profiles. Loading a profile does not connect or write to the controller.

## Automatic TEC output control

**TEC output ON at start / OFF after run** defaults to checked in Time-tab
logging, TEC Sine and TEC PID. It applies to Time-tab logging when ITC4005
temperature reading or a TEC sweep is selected; optical-only logging does not
operate the TEC. With temperature reading only, the existing controller
setpoint is used. Temperature mode, limits and accepted setpoint are checked
before enabling the output. Simulation never operates the hardware.

The TEC stays enabled throughout the measurement, including sweep repeats,
and is switched off after completion, Stop, a run error or shutdown. The final
capture/save and any TEC write finish or cancel before output shutdown starts.
OFF is verified in a separate bounded VISA process, even after cancellation;
instrument controls stay locked until that attempt finishes. Failed verification
is reported explicitly so the controller can be checked. Closing during active
work requests Stop; close again once cleanup finishes, as with existing captures.
Uncheck the option to retain the previous manual-output behavior: the TEC must
already be on and retains its final setpoint. The output command controls only
the TEC channel (`OUTP2`), as documented in the
[Thorlabs Series 4000 programmer reference](https://www.thorlabs.com/software/MUC/4000_Series/Manual/Series4000_SPCI_Programmers_Reference_V3.2.pdf).

## Oszilloskopdaten in der GUI

### Timestamped measurement CSV imports

**Select File… → Load Selected File** also opens measurement logs with semicolon,
comma or tab separators and ISO-8601 timestamps such as
`2026-11-05T14:19:30.000000Z`. Numeric time columns and ordinary scope CSV files
remain supported. UTF-8 BOMs and decimal commas in semicolon/tab files are handled.

In **Import Preview**, keep the timestamp column as **Time column** and choose
the main value in **Amplitude column**. Search and check optional **Additional
measurements to plot**, for example RMS voltage, RMS current, temperature or a
recorded THD column. The measurement names retain the export's exact labels;
indexed suffixes are not assigned an assumed meaning. Empty columns show zero
populated values and cannot be selected as additional measurements.

Timestamped logs use elapsed seconds from the first valid source timestamp;
the UTC origin is shown in the preview and retained in metadata. Each selected
measurement keeps its own timestamps. Blank cells are omitted rather than
filled with zeros or held/interpolated values; actual numeric zero is retained.
The Time plot's **Display measurements** toggles show/hide the selected series.
Each visible measurement or captured channel has its own color-matched, labelled
y-axis and independent scale. All series share the same time axis and time zoom;
units are included when present in the source metadata. This also applies to HDF5 imports.

Enable **Channel math** in the Time tab, enter a formula such as
`CH1 + CH2 / CH3`, then click **Apply** or press Enter. Supported operations are
`+`, `-`, `*`, `/`, `**` (power), parentheses and numeric constants, with normal
arithmetic precedence. `max(expression)` and `min(expression)` return the largest
and smallest finite values, for example `S1/max(S1)` to normalize by the maximum,
or `(S1-min(S1))/(max(S1)-min(S1))` to scale a varying signal from 0 to 1.
`max(S1)` or `min(S1)` alone plots a horizontal line at that value.
Separate up to eight formulas with semicolons to show
multiple results, each on its own y-axis. The available channel names are listed
below the input; measurement names containing spaces or punctuation receive
aliases such as `S1` and `S2`.

Math uses full-resolution samples in the selected time range, after the Time
tab's optional low-pass filter. Hidden source channels can still be operands.
When timestamps differ, other operands are linearly interpolated onto the first
referenced channel's timestamps within their common time range; there is no
extrapolation. Undefined samples, including division by zero, appear as gaps.
Min/max use the full-resolution, filtered, aligned samples in the selected common
time range, ignoring undefined values. Changing the Start/End range recalculates
them; simply zooming the plot does not. A constant signal has no varying range and
produces an undefined result for the min/max normalization formula.
Formulas and the enabled state are included in saved GUI configurations.
Math curves are display calculations; source recordings, FFT and demodulation
continue to use the original channels.
These values are the measurements already present in the file, including any
THD columns; the importer does not reconstruct a raw waveform from them.

Preview and loading run in the background. Wide files are streamed and only
selected measurement arrays are retained. Saving imported measurements as
HDF5 or CSV preserves the UTC origin and selected streams.

### HDF5 measurement selection

HDF5 (`.h5` / `.hdf5`) imports use the same searchable **Additional measurements
to plot** checkboxes as CSV. Choose the main amplitude dataset, then check the
other signals to display together. The list shows saved channel names and
sample counts. Time arrays and nonnumeric metadata are excluded from the
measurement list. A reference also stored among captured channels appears once.

Saved scope/reference channels are initially checked to retain the existing
multi-channel display. Uncheck any signals to omit them from this import.
Changing the primary saved channel automatically selects its own time dataset.
Additional signals use their individual stored time axes when available;
otherwise they use the selected shared time dataset and must have a matching
sample count. Selected signals can be toggled above the Time plot after loading.
HDF5 preview/loading runs in the background and reads only the selected vectors.
Ordinary single-signal and legacy matrix HDF5 imports remain supported.

### Scope acquisition

Im Bereich `Data` gibt es den Abschnitt `Oscilloscope Input`:

1. `Refresh VISA Resources` klicken.
2. Gewuenschte Ressource auswaehlen.
3. Kanal, Punkte und Timeout setzen.
4. `Acquire Oscilloscope` klicken.
5. Die erfassten Daten werden direkt als aktive Datenquelle geladen und koennen wie eine Datei verarbeitet werden.
6. Optional mit `Save Last Scope Capture` als HDF5 speichern.

Die erweiterten Bereiche im Time-Tab sind beim Start eingeklappt: `Logging Mode`,
TEC-Sweep, `Advanced capture settings`, `File / data options`, `Time Domain
Settings`, `Source / Metadata` und `Channel math`. Ein Klick auf den Pfeil oder
die Ueberschrift klappt den Bereich auf bzw. zu. Das Zuklappen aendert keine
Messparameter und laesst aktive Messungen weiterlaufen. Aktivierte Funktionen
werden auch eingeklappt mit `(enabled)` gekennzeichnet; die eigentliche
Aktivierung erfolgt weiterhin ueber die Checkbox im geoeffneten Bereich.

Das Mausrad bzw. Trackpad aendert in der GUI keine Zahlenwerte oder geschlossenen
Auswahlfelder, auch wenn ein Feld den Fokus hat. Stattdessen scrollt die
umgebende Seitenleiste. Werte lassen sich weiterhin per Tastatur, Pfeiltasten,
Spinbox-Pfeilen oder durch bewusste Auswahl setzen. In einer geoeffneten
Auswahlliste funktioniert das Scrollen weiterhin.

**Capture displayed scope window** ist im Time-Tab standardmaessig aktiviert.
Der Capture uebernimmt den am Oszilloskop sichtbaren Zeitbereich: Hauptzeitbasis
mit Position/Delay, oder bei aktivem Wave-Inspector-Zoom das untere Zoomfenster.
Aus dem angehaltenen Record werden nur die entsprechenden Original-Samples
uebertragen, angezeigt und gespeichert. Die Abtastrate bleibt unveraendert;
es findet keine Interpolation oder Reduktion der gespeicherten Messwerte statt.
Alle ausgewaehlten Kanaele verwenden denselben ausgelesenen Fensterbereich.
Ein bereits gestopptes Single-Shot-Signal wird dabei nicht neu getriggert.

Wenn das Fenster mehr Samples als `Sample Points` enthaelt, fordert die GUI
einen hoeheren Wert an, statt unbemerkt das Fenster abzukuerzen oder die
Abtastrate zu verringern. Deaktivieren der Option liest wie bisher den Record
ab dem ersten Sample bis zur eingestellten Punktgrenze. Diese Auswahl wird in
der GUI-Konfiguration gespeichert. Fensterquelle, angeforderte Zeitgrenzen,
Record-Laenge und tatsaechliche Transfer-Indizes stehen in den Capture-Metadaten.
Alte Aufnahmen ohne diese Fenster-Metadaten werden unveraendert geladen.

`Sample Points` begrenzt nur die Anzahl uebertragener Messwerte. Abtastrate,
Zeitbasis und Record Length werden am Oszilloskop eingestellt und durch den
Transfer nicht geaendert. Die Zeitachse stammt aus `WFMOutpre:XINCR?` und
`WFMOutpre:XZERO?` des angehaltenen Records und den ausgewaehlten Sample-Indizes;
die empfangene Punktzahl wird gegen `WFMOutpre:NR_PT?` geprueft.
Auch bei einem einzelnen Kanal wird der vorherige Run/Stop-Zustand danach
wiederhergestellt. Bei Envelope-Daten erscheint eine Fehlermeldung, da deren
Min/Max-Paare keine einfache Folge gleichmaessiger Y-Messpunkte sind.
Die Kalibrierbefehle folgen dem
[Tektronix-Programmierhandbuch](https://download.tek.com/manual/MDO4000-B-C-MSO-DPO4000B-and-MDO3000-Oscilloscope-Programmer-Manual-077051007.pdf).

Unter `Time Range` folgt `Use full capture range` dem gesamten uebertragenen
Datensatz. Sobald Start oder End manuell geaendert wird, schaltet sich diese
Automatik aus: Der eingegebene Ausschnitt bleibt auch nach weiteren Captures
und beim Logging erhalten. Das erneute Aktivieren zeigt wieder den vollen
Bereich. Diese Auswahl wird mit der Konfiguration gespeichert; auch Zeitbereiche
aus aelteren Konfigurationen bleiben erhalten. Start/End sind reine Anzeige-
und Analysegrenzen und aendern weder die Scope-Aufnahme noch die gespeicherten
Rohdaten. Die Bereichseingabe unterstuetzt auch Nanosekunden-Zeitfenster.

Unter **Capture channels** koennen CH1 bis CH4 gemeinsam ausgewaehlt werden.
**Channel (optical)** bleibt der Hauptkanal fuer FFT, Demodulation und die
Auswertung im Recordings-Tab. Der Hauptkanal ist immer enthalten. Die weiteren
Kanaele muessen am Oszilloskop eingeschaltet sein; die Software liest sie aus
demselben angehaltenen Datensatz und stellt den vorherigen Run/Stop-Zustand
wieder her. Ein zusaetzlich ausgewaehlter Referenzkanal wird nur einmal gelesen.

Oberhalb des Zeitplots unter **Display captured channels** lassen sich
die aufgenommenen Kanaele einzeln ein- und ausblenden. Die Zeitkurven erscheinen
gleichzeitig mit festen Kanalfarben und Legende. Zeitbereich, Zeiteinheit und
Anzeige-Tiefpass gelten fuer alle sichtbaren Kanaele; jeder Kanal behaelt seine
eigene Zeitachse und Abtastrate. Zoom reduziert alle Kurven fuer die Anzeige,
waehrend die vollstaendigen Messwerte erhalten bleiben.

Einzelaufnahmen und Logging speichern alle ausgewaehlten Kanaele gemeinsam in
HDF5 oder CSV, einschliesslich ihrer Zeitachsen und Kalibrierinformationen.
Beim erneuten Laden sind sie wieder zusammen darstellbar. Bereits vorhandene
Aufnahmen mit Referenzkanal zeigen auch diesen im Time-Tab. Die Kanal- und
Anzeigeauswahl wird mit der GUI-Konfiguration gespeichert.

Fuer wiederholte Aufnahmen kann `Logging Mode` aktiviert werden. Dort werden
das Intervall zwischen den Startzeitpunkten zweier Akquisen in Sekunden, die
maximale Gesamtdauer in Minuten, HDF5 oder CSV sowie ein Ausgabeordner
gewaehlt. `Start Logging` nimmt sofort die erste Kurve auf und
speichert danach jede Akquise als eigene, zeitgestempelte Datei. Nach Ablauf
der Gesamtdauer wird keine neue Akquise mehr begonnen. `Stop Logging` beendet
die Serie sicher, nachdem eine bereits laufende Aufnahme gespeichert wurde.

Im Tab `Demodulation` koennen Referenzfrequenz und Lock-in-Tiefpass direkt in
`Hz`, `kHz`, `MHz` oder `GHz` eingegeben werden. Ein Wechsel des Praefixes
erhaelt dabei den physikalischen Frequenzwert.

## RF Capture

The **RF Capture** tab beside Frequency Sweep acquires the complete oscilloscope
RF Normal spectrum. It uses the same Tektronix MDO RF transfer as the sweep, with
a scope-only connection. Select the RF input/trigger setup on the scope, choose
its VISA resource (or **Use Time tab scope**), then **Capture RF spectrum**.
Frequency is plotted in Hz with SI prefixes, and power in dBm. The readout shows
capture time, center, span, RBW, point count and the largest spectral bin.

**Use scope RF settings** is enabled by default. Uncheck it to set center/span
in MHz and RBW in Hz from the tab. Captures run a new single sequence and wait
for acquisition to stop before downloading the trace. **Acquisition wait** bounds
the trigger wait; **VISA timeout** bounds individual queries. The scope frequency
preamble supplies each bin's frequency; original trace values and units are also
saved. See the [Tektronix programmer manual](https://download.tek.com/manual/MDO4000-B-C-MSO-DPO4000B-and-MDO3000-Oscilloscope-Programmer-Manual-077051007.pdf).

Enable **Logging mode**, choose an existing output folder and HDF5/CSV, and press
**Start RF logging**. Defaults are one spectrum every 10 s and a 60 min maximum;
set the maximum to zero for **Until Stop**. Slow acquisitions skip missed slots.
Every complete spectrum is saved as `rf_...h5/.csv` with frequency, dBm power,
raw data, instrument settings and timestamps. A diagnostic `.log` records the
session and any error. A failed acquisition/save stops the run; incomplete data
is not published. Stop cancels active acquisition and allows an ongoing file
save to finish. Scope I/O runs in a cancellable process, and other instrument
modes are locked while RF capture/logging is active.

Use **Save spectrum…** for a single acquisition and **Open RF spectrum…** to
reopen a saved RF file in this tab. **Export plot PNG…** saves the application's
spectrum plot; it is not a literal oscilloscope-screen image. RF data is separate
from the time-waveform analysis in Recordings and Capture Playback. RF settings
are included in the optional GUI configuration files.

## Modulationsfrequenz suchen

Der Tab `Frequency Sweep` integriert den Workflow aus
`modulation_freq_searcher` direkt in diese Anwendung:

1. Mit `Refresh VISA` die Ressourcen laden und AWG sowie RF-Oszilloskop
   auswaehlen. Die Oszilloskop-Auswahl des normalen Datenimports wird mit dem
   Sweep-Tab synchronisiert.
2. Sweep-Typ und AWG-Wellenform auswaehlen und Start, Stop, Schrittweite, Scope-Fenster,
   RBW, Mittelungen und Messungen pro Schritt einstellen. Mit
   `Evaluation Freq. Offset` kann die Messfrequenz gegenueber der jeweiligen
   AWG-Frequenz verschoben werden: `Messfrequenz = AWG-Frequenz + Offset`.
   Der Standardwert ist `0 Hz`.
   Fuer den AFG1062 stehen die Sweep-Traeger Sine (bis 60 MHz), Square
   (bis 30 MHz) und Ramp (bis 2 MHz) zur Auswahl.
3. `Start Scan` klicken. Fuer jeden AWG-Frequenzschritt wird das RF-Fenster des
   MDO3024 gesetzt, die Amplitude aus `CURVE?` gelesen und live geplottet.
4. Der beste Messpunkt wird unter dem Plot angezeigt. Mit
   `Use Best Frequency for Demodulation` wird diese Frequenz direkt als
   Lock-in-Referenz uebernommen.
5. Ergebnisse koennen automatisch oder ueber `Save Results...` als CSV
   gespeichert werden. `File > Export Graph...` exportiert den Sweep-Plot.

Zusaetzlich stehen Amplituden- und Offset-Sweeps aus dem Ursprungsprojekt zur
Verfuegung. `Mock mode` erzeugt eine synthetische Resonanzkurve und erlaubt
einen Funktionstest ohne angeschlossene Hardware.

## Rectangular + Ramp fuer Sagnac FOCS

Im Feld `Carrier Waveform` steht zusaetzlich `Rectangular + Ramp` zur
Verfuegung. Dieser Modus ist ein fester ARB-Ausgang und veraendert die
bestehenden Sine-, Square- und Ramp-Sweeps nicht.

1. Rechteckfrequenz (Standard 395 kHz), Rechteckamplitude (Standard 2,4 Vpp),
   Rampensteigung in mV pro Rechteckperiode und die Anzahl ganzer Perioden im
   ARB-Record (Standard 10) einstellen.
2. Die GUI zeigt den vollstaendigen Record samt absichtlich wiederkehrendem
   Rampen-Reset, ARB-Wiederholfrequenz, effektiver Sample-Rate, Sample-Anzahl,
   Gesamtamplitude und notwendigem DC-Offset an.
3. `Upload / Apply` uebertraegt die 14-Bit-Samples direkt per VISA in den
   Edit-Speicher des AFG1062. ArbExpress ist nicht erforderlich.
   Fuer die automatische binaere Upload-Pruefung wird AFG1062-Firmware 1.0.3
   oder neuer benoetigt.

Ein vom AFG nach dem Binaertransfer gemeldetes `-201, Invalid while in local`
wird nur dann als Firmware-Warnung behandelt, wenn Recordlaenge, alle 14-Bit-
Samples, ARB-Frequenz, Amplitude, DC-Offset und Ausgangsstatus anschliessend
erfolgreich vom Instrument zurueckgelesen wurden.

Die Wiederholfrequenz wird als `f_ARB = f_mod / N_Perioden` gesetzt. Die
Sample-Anzahl wird automatisch so gewaehlt, dass jede Rechteckperiode exakt
50 % Tastgrad hat und weder 1.048.576 Punkte noch 300 MS/s ueberschritten
werden.
Vor dem Einschalten von Kanal 1 setzt die Software die berechnete gesamte
AFG-Amplitude und den DC-Offset, damit der gewaehlte Rechtecksprung trotz der
Rampenbewegung konstant bleibt.

## Serrodyne Dither

`Carrier Waveform > Serrodyne Dither` erzeugt einen reinen Serrodyne-Saegezahn
ohne Rechteckanteil und ohne additiv ueberlagerte Niederfrequenzspannung. Die
langsame Sinusschwingung moduliert ausschliesslich den Phaseninkrement bzw. die
momentane Saegezahnfrequenz:

`f_saw(t) = f_Q + Delta_f_d * sin(2*pi*f_d*t)`

Die GUI bietet `f_Q` (Standard 250 kHz), `Delta_f_d` (Standard 8 kHz), `f_d`
(Standard 7,3 Hz), ein vorzeichenbehaftetes `V_pi`, die Anzahl ganzer
Ditherperioden und optional die optische Laufzeit `tau`. Positives `V_pi`
erzeugt einen steigenden, negatives `V_pi` einen fallenden Saegezahn. Die
AFG-Ausgangsamplitude wird automatisch auf den positiven Betrag `2*abs(V_pi)`
bei 0 V DC-Offset gesetzt. Frequenzbereich, Recorddauer, ARB-Wiederholfrequenz,
effektive Sample-Rate, Punktzahl, Sampledichte und bei gesetztem `tau` auch
`beta_d = 2*pi*tau*Delta_f_d` werden angezeigt.

Der obere Vorschauplot zeigt echte Samples der ersten zehn schnellen
Saegezahnperioden; der untere Plot zeigt die momentane Frequenz ueber den
kompletten Dither-Record. `Upload / Apply` verwendet denselben direkt
verifizierten AFG1062-VISA-Upload wie `Rectangular + Ramp`.

# Recording visualization

Select **Optical frequency 1** (default 50 Hz). To evaluate a second component,
enable **Evaluate second optical frequency**, enter **Optical frequency 2**, and
click **Plot recordings / Refresh**. With both enabled, a joint sine/cosine fit
extracts the two peak amplitudes from each waveform. They appear as separate
curves with frequency labels and separate table columns. Optional filtering
applies before the fit. Optical/reference division uses the recorded reference's
50 Hz peak current for both optical components, and normalization divides each
displayed optical curve by its own maximum. Frequency changes require Refresh;
the second-frequency checkbox can hide a previously loaded second curve.

The **Recordings** sidebar has independent plot toggles for optical amplitude,
and a **Divide optical current by reference** checkbox. This divides each
optical 50 Hz peak current by the corresponding reference peak current before
optional normalization. Set **Optical ratio scale (A/V)** and **Reference scale
(A/V)** to the channel calibrations; both default to 1. The ratio is unitless.
Missing or zero references produce gaps and blank table values. Unchecking
restores optical amplitudes.

The overlay toggles also include
ambient temperature, TEC temperature and reference current. All enabled series
share the capture-time graph. Temperatures use a separate °C axis and their
individual reading timestamps when available. Reference current has its own
axis and is computed from the reference waveform's 50 Hz peak voltage using
**Reference scale (A/V)**; enter your current probe's calibration (default 1 A/V).
The optional waveform filters apply to both optical and reference amplitude
extraction. Normalization divides optical and reference values by their own
respective maxima; temperatures remain in °C. Missing readings appear as gaps
and unavailable series are reported in the sidebar. The table includes the
values paired with each waveform. Toggle and scale changes reuse loaded data.

The **DMM voltage**, **TEC DC offset** and **TEC commanded setpoint** toggles
display values saved by TEC Sine logging. The continuous TEC/DMM trace files in
the selected folder are loaded automatically: every DMM reading, verified TEC
setpoint and available measured TEC temperature uses its own timestamp, including
samples between scope captures. These samples are plotted without creating a
table row for each sample. DMM voltage uses its own voltage axis; a commanded TEC
value is distinct from a measured TEC temperature. Choose **DC offset temperature** in the x-axis selector to compare
optical amplitudes, DMM voltage and distortion across the offset sweep instead
of capture time. File order remains chronological across repeated sweeps.

Enable **Evaluate / plot optical THD (%)** to calculate THD from the saved raw
optical waveforms, including recordings loaded before THD was enabled. No
pre-recorded THD value is required. The calculation runs in the background and
keeps the current plots visible. Changing the highest harmonic (default 10) or
Optical frequency 1 (the fundamental, default 50 Hz) recalculates THD
automatically. Toggling an already calculated THD curve reuses the results.
THD-F is
`100 * sqrt(A2^2 + ... + AH^2) / A1`, excluding DC and broadband noise; this is
THD, not THD+N ([definition](https://www.mathworks.com/help/simscape-electrical/ref/totalharmonicdistortion.html)).
It uses a joint sine/cosine fit of the **unfiltered** optical waveform, so
display filter cutoffs cannot hide distortion. Without filters, the displayed
50/100 Hz components reuse that harmonic fit. Short records are evaluated
without a minimum cycle count. A sample rate strictly above twice the highest
harmonic and enough samples to solve the harmonic fit are required.
A zero/too-small fundamental or insufficient bandwidth produces a gap and
warning, without discarding the other recording values. THD uses a separate
percent axis and is unaffected by normalization or reference-current division.
Large records use a bounded-memory QR fit.

## Capture playback

The **Capture Playback** tab is immediately before Snake. Select a capture
directory and click **Load directory**, then **Play**. Files play in natural
filename order, which is chronological for the application's timestamped
recordings. **Frame interval** defaults to **1 second per frame** and can be
changed during playback. Use **Previous**, **Next**, or the frame number to
inspect individual captures. Playback loops by default and pauses when leaving
the tab. Subdirectories are included only when selected.

The plot shows the original time/amplitude samples without filtering,
normalization or harmonic analysis. **Auto-range each frame** can be disabled
to compare waveforms with fixed axes; **Fit view** fits the current capture.
A small upper-right metadata overlay shows the filename/frame, capture time,
recorded temperatures, TEC target/offset, DMM voltage and available sweep values.
Hover over it for complete file metadata, or uncheck **Show metadata** to hide it.

HDF5, CSV/TXT, Tektronix WFM and NumPy captures use the same importer as the
Time tab. Directory scans and file reads run in the background; only the current
frame and the next prefetched frame are retained. Unreadable files are skipped.
Slow file reads extend the frame interval without dropping captures. Playback
settings are included in saved GUI configurations; loading settings does not
start playback or load a directory automatically.

## TEC temperature sine, offset sweep and logging

The **TEC Sine** tab continuously sends
`T(t) = center + amplitude * sin(2*pi*frequency*t)` to the ITC4005 over USB.
Set the center temperature, amplitude (**peak**, in °C), and frequency in Hz,
mHz or µHz. The preview shows one period and the last verified setpoint.
Defaults are 25 °C center, ±1 °C amplitude, 1 mHz (1000 s period), and a 5 s
setpoint update interval. The sine starts at the center and rises.

Select or enter the USB VISA resource (or **Use Time tab inputs**) and press
**Start sine**. With logging disabled, no oscilloscope acquisition or recording is performed.
The top of the tab shows the **measured TEC temperature**, in °C, with its
reading time. Select the ITC4005 USB resource: while the tab is visible and
idle, the sensor is read every five seconds; **Refresh temperature** reads it
on demand. During a sine/sweep run, the reading follows each verified setpoint
write in the same isolated operation, so no separate reader competes with the
controller. Idle reads pause while other instrument work owns the hardware.
Failed readings show **unavailable** (with the last reading if one exists).
Reading the sensor does not enable the TEC or change its setpoint.

Use the small **Setpoint** box and **Set** button beside the temperature reading
to apply a single temperature and enable the TEC output. The command is verified
against the controller's temperature limits. It holds that setpoint until
another command changes it; a later sine, offset sweep or PID run can overwrite
it. The single setting does not change the sine/sweep parameters. During a run,
the Set button is disabled to keep controller access sequential. The value is
included in saved GUI configurations.

Setpoint readback separately verifies accepted commands. The TEC must be in
temperature-control mode, and the complete center ± amplitude
range is checked against its configured limits before the first write.
For nonzero amplitude, choose an update interval giving at least 20 setpoints per period. Writes run
sequentially in an isolated process; if USB is slow, missed updates are skipped
and the sine phase follows elapsed time. The actual temperature follows the
controller's thermal dynamics.

It runs until **Stop**, a communication/verification error, or application
shutdown. Automatic TEC output control defaults to on (see above). Hardware access is shared
with PID, scope logging and frequency sweeps. Data files are saved only when
the logging group is enabled.

### DC offset sweep and paired scope/DMM logging

Enable **Sweep DC offset** and set minimum, maximum, increment, dwell per offset
and repeat count. The sine phase remains continuous while the center temperature
steps through the range; **Amplitude = 0** runs a pure DC sweep. The maximum
offset is included even for a non-divisible increment, each offset gets its full
timed dwell, and all repeats are included in the duration. A dwell must be at
least as long as the setpoint update interval. The complete offset ± AC envelope
must fit the TEC limits. This is a timed sweep, without waiting for thermal
stabilization; select dwell times appropriate to the setup.

Enable **Log optical scope + DMM**, select the optical scope VISA/channel, transfer
points, trigger/read timeouts, capture interval, HDF5 or CSV, and an existing
output folder. **Use Time tab inputs** copies scope and TEC selections.
Set the scope timebase, trigger source/level and input scale beforehand.
Each acquisition is a fresh normal-triggered single sequence. **Include Keithley
voltage** starts the meter if necessary and requires a DC/AC voltage function.
Every completed DMM voltage reading is saved in an additional
`tec_sine_trace_...h5/.csv` file in the same folder. Every verified TEC setpoint
and available measured TEC temperature is also saved there. Each sample has its
own timestamp and is flushed immediately; storage is independent of the scope
capture interval and the live plot's history limit. Each waveform still contains
the latest paired DMM voltage, timestamp and age for compatibility. Recordings
prefers the full trace for that session, avoiding duplicate plotted samples.

Files use the same `scope_YYYYMMDD_HHMMSS_mmm_CHANNEL_index.h5/.csv` format as
Logging Mode and open directly in **Recordings**. They contain the full optical
waveform, capture/session timestamps, verified TEC command and command age,
DC offset and sweep settings, sine settings, and DMM voltage/function/timestamp.
TEC and DMM readings are not simultaneous. Captures spanning a DC offset change
are flagged and warned about in Recordings; the plotted offset is the start
value. Actual TEC temperatures in the trace come from the existing TEC update
worker; the scope process does not access the TEC controller. The command and
DC offset can be plotted separately from measured temperature.

TEC updates, scope captures and meter reads run independently. Slow scope
transfers do not block the sine; missed capture slots are skipped. Defaults are
one TEC update every 5 s (0.2 Hz), one DMM reading every 1 s (1 Hz), and one scope
capture every 10 s. Instrument communication can extend these intervals. The
sample rate within a scope waveform is determined by the scope timebase and
transfer settings, independently of these intervals. Waveform files are
published only after a complete save. A scope/save error or missing, stale or
failed **required** DMM voltage stops the run and performs the configured TEC
output cleanup.
Stop cancels active acquisitions; a save already in progress is completed.
The instrument lock stays held until both the controller and scope workers finish.
With an offset sweep, total duration replaces the maximum logging time. Without
a sweep, **Maximum time (no sweep)** limits the run; zero means Until Stop.

### Keithley 2000 readings via RS232

The same tab can display live measurements from a **Keithley 2000** connected
through a USB-to-RS232 adapter. In the sidebar's Keithley section, use **Find
serial ports** or enter the COM port, and match the baud rate and flow control
to the meter's RS232 menu. Defaults are **9600 baud, 8 data bits, no parity,
one stop bit, no flow control**. XON/XOFF is also supported. Enable RS232 and
SCPI on the meter; hardware RTS/CTS handshaking is disabled. Protocol details
are in the [Keithley 2000 manual](https://download.tek.com/manual/2000-900_J-Aug2010_User.pdf).

Select DC voltage (default), AC RMS voltage, DC current, AC RMS current,
2/4-wire resistance or frequency, with the corresponding input connections.
**Start meter** works independently of the temperature sine. Alternatively,
check **Start/stop meter with sine** to start reading alongside the sine and
stop that reading session when the sine stops. A meter session already running
independently remains independent. Default read interval is 1 s and response
timeout is 5 s; increase the timeout for slow measurement settings.

The app verifies `*IDN?`, uses `CONF` to select the function with its default
settings, and requests a fresh single measurement with `READ?`. CR, LF and
combined response terminators are accepted. The numeric value, units and read
completion timestamp appear above a trend plot; only the last 5000 points are
kept in the live plot's memory. With scope logging and **Include Keithley voltage**
enabled, all readings during the run are saved, including those between waveforms.
Without scope logging, no recording file is created. AC readings are meter RMS values,
not separate 50/100 Hz amplitudes. Meter I/O runs separately from TEC updates;
slow reads skip missed read slots. An unrecoverable communication error or
overrange reading stops the meter and shows the reason without stopping the sine, except
when that voltage is required by an active logging run. Stop
cancels pending reads, returns local front-panel control and closes the port.

Transient serial timeouts, damaged replies and adapter disconnects are retried
automatically, up to three recovery attempts. The first timeout clears the
failed exchange and restores the measurement setup; subsequent attempts reopen
and identify the adapter's instrument. Adapter I/O errors reopen immediately.
Required scope logging waits for a new valid DMM sample during this bounded
recovery, instead of pairing a stale voltage or immediately aborting the sweep.
Overrange readings and recording disk errors remain terminal errors. Missed
readings are not filled in. The meter is explicitly configured for one reading
per query with internal trace-buffer feeding disabled; see the
[Keithley manual's TRACe subsystem](https://download.tek.com/manual/2000-900_J-Aug2010_User.pdf#page=199).

Each TEC Sine trace has an accompanying `tec_sine_trace_....log` diagnostic file.
It saves serial failures, recovery attempts and their raw serial details, plus
TEC/control and recording errors. A confirmed TEC control failure cancels scope
logging and preserves the original cause through output cleanup. These logs are
separate from the HDF5/CSV measurements and are ignored by Recordings/playback.

If identification fails, use **Copy serial details** after the meter stops to
copy the COM port, baud/flow settings and recent transmitted/received bytes.
The status text itself can also be selected and copied. Startup ignores echoed
commands and stale lines while waiting for a valid `*IDN?` response and retries
identification once. Before sending SCPI, startup sends Ctrl-C and waits for a
device-clear acknowledgment (`DCL`) or the configured timeout; it does not flush
away the acknowledgment or send identification during the clear operation.
**Command terminator** defaults to **Auto**: try CR, then clear and retry with
CRLF, retaining the successful terminator for subsequent reads. Explicit CR,
CRLF and LF choices are available. The diagnostic trace includes clear traffic
and the active terminator. `DCL` is never accepted as a meter identity.
Quoted identity fields are supported; a different Keithley
model is still rejected. Garbled/non-ASCII data points to checking baud rate,
8N1 framing, COM selection and the RS232 cable before changing the identity check.

## TEC PID working-point optimization

The **TEC PID** tab, immediately before the mini-game, adjusts the ITC4005 TEC
temperature to improve the transducer's measured 50 Hz current signal while
suppressing its 100 Hz harmonic. It uses a bounded extremum-seeking loop:

`J = (A50 - weight * A100) / initial_A50`

Both amplitudes are **peak voltages at the scope input**, jointly fitted at
50 and 100 Hz with a DC offset. Configure the current probe/transducer scale
on the scope consistently. Weight defaults to 1; increase it to penalize 100 Hz
more strongly. The objectives can compete, so the loop seeks a **local weighted
optimum**, rather than guaranteeing both independent extrema or a global optimum.
An ordinary amplitude-setpoint PID cannot determine the direction toward an
unknown maximum. Instead, each cycle measures center-minus-probe and
center-plus-probe, estimates the score gradient, applies a PID correction to
the center, then commands and measures that new center. The ITC4005 continues
to run its own internal temperature-control loop.

1. Start with **Simulation** (default, no hardware; thermal time runs 60x faster).
2. For hardware, choose separate scope and ITC4005 VISA resources, or use
   **Use Time tab inputs**. Configure the scope timebase, input scale and trigger
   source/level first. The transferred waveform must span at least 0.2 s with
   a sample rate above 200 Hz. The harmonic fit uses up to the first two seconds,
   with anti-alias filtering before reducing large records.
3. Set suitable TEC bounds and starting temperature for your transducer.
   The example defaults are 20–30 °C, starting at 25 °C; they are **not measured
   device limits**. The center leaves room for symmetric ±0.2 °C probes.
   The default maximum center move is 0.1 °C/cycle (probe transitions are separate).
4. The initial gains are Kp=0.1 °C², Ki=0 °C²/s and Kd=0 °C²·s, acting on
   the normalized gradient in 1/°C. They are conservative guesses. Integral
   accumulation is conditional on the output and move limits; a gradient sign
   change or deadband resets it. The time step uses actual elapsed cycle time.
5. Set **Settle / step observation** (default 300 s) and **Minimum read interval**
   (default 60 s). Each verified setpoint write is followed by the settling wait,
   then a newly armed normal-triggered single acquisition. Missing triggers time
   out; stale records and forced auto triggers are not used. Scope trigger source,
   level and timebase remain those configured on the instrument. Acquisition/run
   and trigger mode are restored after each completed read. A default cycle takes
   at least 15 minutes plus I/O and analysis. Acquisition never overlaps another.
6. Optionally run **Measure calibration** first. It measures the settled baseline,
   samples a positive temperature step over the observation period, measures the
   negative probe and returns to the start. Use at least four sampling intervals
   and preferably enough observation time to see the response plateau. A resolved
   63% response crossing suggests a dwell of at least five response times;
   local concave score curvature suggests an initial Kp. These estimates include
   communication/acquisition delay. Flat, drifting or unresolved responses are
   reported rather than producing a timing estimate. **Use calibration estimates**
   explicitly copies the proposed gains and dwell; simulation estimates cannot
   be applied in hardware mode. Retune after changing the harmonic penalty.
7. **Start optimization** runs the configured number of cycles (default 100).
   Live plots show both harmonics, commanded/measured TEC temperature and score.
   Every measurement is flushed to a unique CSV in the selected log folder;
   adjacent JSON files preserve settings and calibration estimates. Raw waveforms
   are analyzed but are not saved by this tab.

Hardware access is shared with scope logging and frequency sweeps; a real PID
run locks those operations until its worker has finished, including TEC output
shutdown. The TEC must be in temperature mode, and every command respects controller limits.
Bad signal, failed readback, a measured temperature outside the chosen bounds,
or a settled temperature outside the configured tolerance stops the run.
**Stop** cancels waits/acquisition and then disables the TEC output when automatic
output control is checked. In manual-output mode it retains the last setpoint,
including a probe setpoint if stopped mid-cycle. VISA runs in a disposable
process; cancelling during a scope transaction may leave the scope stopped or
armed in single-sequence mode. A completed optimization ends at its final center.

## Optional recording inputs

**TEC temperature sweep** in Logging Mode optionally sets an ascending ITC4005
temperature sequence using **Minimum**, **Maximum**, **Increment** (°C), and
**Time per step** (minutes). For example, 20–30 °C with a 1 °C increment and
60 minutes per step records 11 setpoints over 660 minutes, including a full
60-minute dwell at 30 °C. Sweep duration replaces **Maximum Time**; the ordinary
recording interval still controls captures, with an extra capture at each step
boundary when needed. The maximum is included even if the increment does not
divide the range exactly. **Repeat count (N)** defaults to **1** and runs the
complete range N times. Each repetition includes the full dwell at maximum
before restarting at minimum. The displayed total duration and recording stop
time include all repetitions; saved files also identify the repetition number.

Setpoints are applied between captures in the isolated VISA process using
`SOUR2:TEMP`, with readback verification before waveform acquisition. A long
capture or retry can delay a transition; the next target follows elapsed session
time. The TEC must be in temperature-control mode. Controller
temperature limits are respected. Failed setpoint application stops logging.
Automatic output control disables the TEC after completion or Stop. In manual
output mode the final commanded temperature is retained. This is
a timed setpoint sweep, not a wait-for-stabilization mode. Every saved file
includes the commanded target, step number and schedule, alongside measured
TEC temperature. All setpoint writes are disabled when the sweep is unchecked.

In **Logging Mode**, each additional input has its own checkbox and defaults to
off. The main oscilloscope channel is the optical channel (normally CH1).

- **Record reference channel**: select a different channel (normally CH2).
  The scope is stopped while both channels are transferred from the same record,
  then its previous acquisition state is restored. Keep both channels enabled
  on the oscilloscope. If a hung driver must be killed during a paired transfer,
  check that the oscilloscope is running before continuing.
- **Read ITC4005 TEC temperature**: select or enter its USB VISA resource.
  **Refresh VISA Resources** also populates this list. `MEAS:TEMP?` reads the
  temperature and `UNIT:TEMP?` identifies its unit; results are converted to °C.
- **Read T4200 ambient temperature**: enter its COM port and select A or B.
  Serial settings are 9600 baud, RTS on and DTR off, following the supplied
  class. Set the instrument to °C. The observed response contains five bytes:
  one prefix byte (`06`) and a four-byte little-endian float. The float offset
  defaults to 1. The reader waits only for the prefix plus the four float bytes,
  with bounded reads that also handle fragmented responses.
  Each raw response is saved as `ambient_response_hex` for inspection.

Each recording remains a single file. HDF5 stores the optical waveform in
`time`/`amplitude`, and the reference waveform in
`reference_time`/`reference_amplitude`, with its own calibration metadata.
Paired CSV tables contain `TIME`, the optical channel, `REFERENCE_TIME`, and
the reference channel. CSV requires equal channel sample counts; use HDF5
otherwise. Existing default plots continue to use the optical waveform.
Both formats include temperature values, units, individual reading timestamps,
and error/status fields in their metadata. Sensor read errors do not discard
waveforms. Temperature readings occur sequentially after waveform transfer,
so their timestamps differ from the waveform capture timestamp.

Install `requirements.txt` for PySerial support. These options also run inside
the isolated acquisition process.

Long-running oscilloscope recording retries communication failures with fresh
VISA connections after 5, 10 and 20 seconds. After three unsuccessful retries,
recording stops and leaves the GUI available. Calibration query failures abort
the capture instead of saving data with default scaling. File-save failures stop
recording immediately. Diagnostics are written to `scope_recording.log` in the
recording directory (rotated at 2 MB with three backups). When launched through
`signal_visualization_app_main.py`, Python exception and fatal crash traces are
written to `%LOCALAPPDATA%/SignalVisualizationApp/crash.log`.
VISA acquisition runs in a separate Python process. A hard deadline of the
greater of 120 seconds or 12 times the configured VISA timeout per waveform
channel (plus a small budget for enabled temperature inputs) stops a hung
process and triggers the same bounded reconnect attempts. Stop cancels the
current acquisition. Incomplete recordings use a `.partial` suffix and are
published under the final filename only after saving completes.

**Update plots during recording** defaults to off: full-resolution filtering,
FFT and automatic demodulation otherwise run after every capture and can block
the GUI. All files retain full-resolution samples, and the latest capture remains
available through **Save Last Scope Capture**. An instrument that is itself
unresponsive may still require restarting, but its VISA worker can be stopped
without restarting the GUI.

Use the **Recordings** tab to select a directory containing GUI recordings
(`.csv`, `.h5`, or `.hdf5`), then click **Plot recordings / Refresh**.
Enable **Include nested subdirectories** to process a directory tree.
Each waveform contributes one 50 Hz **peak** amplitude, fitted using sine,
cosine and a DC offset. Capture timestamps provide actual local capture time
on the x-axis, with adaptive clock/date labels. Timestamps are read from capture
metadata or GUI filenames (`scope_YYYYMMDD_HHMMSS_mmm_CHANNEL_INDEX`);
files without timestamps use natural filename order and file index instead.
The table lists each file and its extracted value; failed files are listed below.

Optional high-pass and low-pass cutoffs are in Hz; **0 disables each filter**.
They filter each waveform before amplitude extraction, using a fourth-order
zero-phase Butterworth filter. Cutoffs near 50 Hz reduce the extracted amplitude.
Install `requirements.txt` to include SciPy, which provides the filters.
