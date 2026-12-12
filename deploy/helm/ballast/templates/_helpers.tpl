{{- define "ballast.name" -}}
{{- printf "%s-ballast" .Release.Name | trunc 63 | trimSuffix "-" -}}
{{- end -}}

{{- define "ballast.selector" -}}
app.kubernetes.io/name: ballast
app.kubernetes.io/instance: {{ .Release.Name | quote }}
{{- end -}}

{{- define "ballast.image" -}}
{{- $digest := required "image.digest is required" .Values.image.digest -}}
{{- if not (regexMatch "^sha256:[0-9a-f]{64}$" $digest) -}}
{{- fail "image.digest must be sha256:<64 lowercase hex digits>" -}}
{{- end -}}
{{- if not (has .Values.profile (list "standard" "fips")) -}}
{{- fail "profile must be standard or fips" -}}
{{- end -}}
{{- if not (has .Values.tier (list "sovereign-local" "confidential-cpu" "confidential-gpu")) -}}
{{- fail "invalid assurance tier" -}}
{{- end -}}
{{- if ne .Values.tier "sovereign-local" -}}
{{- if or (ne .Values.profile "fips") (hasKey .Values.ramfsWeights "emptyDir") -}}
{{- fail "confidential tiers require profile=fips and a ramfs volume instead of emptyDir" -}}
{{- end -}}
{{- end -}}
{{- printf "%s@%s" .Values.image.repository $digest -}}
{{- end -}}
