{% macro resolve_city_timezone_map() %}
    {% set tz_map = {} %}

    {% set raw_tz = var('city_timezones', {}) %}
    {% if raw_tz is mapping %}
        {% for city_name, tz_val in raw_tz.items() %}
            {% if tz_val is not none and (tz_val | string | trim) != '' %}
                {% do tz_map.update({(city_name | string | trim): (tz_val | string | trim)}) %}
            {% endif %}
        {% endfor %}
    {% endif %}

    {% set sources = var('city_sources', {}) %}
    {% if sources is mapping %}
        {% for src_key, cfg in sources.items() %}
            {% if cfg is mapping %}
                {% set city_label = (cfg.get('city') or src_key) | string | trim %}
                {% set src_tz = cfg.get('timezone') %}
                {% if src_tz is not none and (src_tz | string | trim) != '' and city_label not in tz_map %}
                    {% do tz_map.update({city_label: (src_tz | string | trim)}) %}
                {% endif %}
            {% endif %}
        {% endfor %}
    {% endif %}

    {{ return(tz_map) }}
{% endmacro %}


{% macro resolve_city_holiday_map() %}
    {% set cal_map = {} %}

    {% set raw_cal = var('city_holiday_calendars', {}) %}
    {% if raw_cal is mapping %}
        {% for city_name, cal_val in raw_cal.items() %}
            {% if cal_val is not none and (cal_val | string | trim) != '' %}
                {% do cal_map.update({(city_name | string | trim): (cal_val | string | trim)}) %}
            {% endif %}
        {% endfor %}
    {% endif %}

    {% set sources = var('city_sources', {}) %}
    {% if sources is mapping %}
        {% for src_key, cfg in sources.items() %}
            {% if cfg is mapping %}
                {% set city_label = (cfg.get('city') or src_key) | string | trim %}
                {% set src_cal = cfg.get('holiday_calendar') %}
                {% if src_cal is not none and (src_cal | string | trim) != '' and city_label not in cal_map %}
                    {% do cal_map.update({city_label: (src_cal | string | trim)}) %}
                {% endif %}
            {% endif %}
        {% endfor %}
    {% endif %}

    {{ return(cal_map) }}
{% endmacro %}


{% macro resolve_selected_city_keys() %}
    {% set cities_var = var('cities', []) %}
    {% set city_var = var('city', '') %}
    {% set selected = [] %}

    {% if cities_var is string %}
        {% if (cities_var | trim) != '' %}
            {% do selected.append(cities_var | trim) %}
        {% endif %}
    {% elif cities_var is iterable and (cities_var | length) > 0 %}
        {% for item in cities_var %}
            {% if item is not none and (item | string | trim) != '' %}
                {% do selected.append(item | string | trim) %}
            {% endif %}
        {% endfor %}
    {% elif city_var is not none and (city_var | string | trim) != '' %}
        {% do selected.append(city_var | string | trim) %}
    {% endif %}

    {{ return(selected) }}
{% endmacro %}


{% macro resolve_active_city_sources() %}
    {% set city_sources = var('city_sources', {}) %}
    {% set selected_keys = resolve_selected_city_keys() %}
    {% set mode = var('source_mode', 'beijing_minio') | string | trim %}
    {% set resolved = [] %}

    {% if selected_keys | length == 0 %}
        {% if mode in ('replay_parquet', 'vietnam_sample') %}
            {{ return([]) }}
        {% elif mode == 'beijing_minio' %}
            {% set selected_keys = ['Beijing'] %}
        {% elif mode == 'chiangmai_minio' %}
            {% set selected_keys = ['ChiangMai'] %}
        {% elif mode == 'beijing_sample' %}
            {% set selected_keys = ['BeijingSample'] %}
        {% elif city_sources is mapping and mode in city_sources %}
            {% set selected_keys = [mode] %}
        {% else %}
            {{ exceptions.raise_compiler_error(
                "Unknown source_mode '" ~ mode ~ "'. "
                ~ "Select a configured city via --vars '{cities: [\"ChiangMai\"]}' (or vars.city), "
                ~ "or use a supported source_mode: beijing_minio, chiangmai_minio, beijing_sample, vietnam_sample, replay_parquet."
            ) }}
        {% endif %}
    {% endif %}

    {% for key in selected_keys %}
        {% if not (city_sources is mapping) or key not in city_sources %}
            {% set available = (city_sources.keys() | list | sort | join(', ')) if (city_sources is mapping) else '(none)' %}
            {{ exceptions.raise_compiler_error(
                "Unknown city source '" ~ key ~ "' in vars.city_sources. "
                ~ "Add '" ~ key ~ "' under vars.city_sources in dbt/dbt_project.yml (or pass it via --vars). "
                ~ "Configured city_sources: " ~ available ~ "."
            ) }}
        {% endif %}

        {% set cfg = city_sources[key] %}
        {% if not (cfg is mapping) %}
            {{ exceptions.raise_compiler_error(
                "Invalid city_sources entry for '" ~ key ~ "': expected a mapping with 'format' and 'path'."
            ) }}
        {% endif %}

        {% set src_format = (cfg.get('format', 'parquet') | string | trim | lower) %}
        {% if src_format not in ('parquet', 'csv') %}
            {{ exceptions.raise_compiler_error(
                "Unsupported format '" ~ src_format ~ "' for city source '" ~ key ~ "'. "
                ~ "Supported formats are: parquet, csv."
            ) }}
        {% endif %}

        {% set src_path = (cfg.get('path', '') | string | trim) %}
        {% if key == 'Beijing' and (var('beijing_source_path', '') | string | trim) != '' %}
            {% set src_path = (var('beijing_source_path') | string | trim) %}
        {% elif key == 'ChiangMai' and (var('chiangmai_source_path', '') | string | trim) != '' %}
            {% set src_path = (var('chiangmai_source_path') | string | trim) %}
        {% endif %}

        {% if src_path == '' %}
            {{ exceptions.raise_compiler_error(
                "Missing 'path' for city source '" ~ key ~ "' in vars.city_sources."
            ) }}
        {% endif %}

        {% set default_city_var = (var('default_city', '') | string | trim) %}
        {% if cfg.get('city') is not none and (cfg.get('city') | string | trim) != '' %}
            {% set city_label = (cfg.get('city') | string | trim) %}
        {% elif key == 'ChiangMai' and default_city_var != '' %}
            {% set city_label = default_city_var %}
        {% else %}
            {% set city_label = key %}
        {% endif %}

        {% set city_col = (cfg.get('city_column', '') | string | trim) %}

        {% do resolved.append({
            'key': key,
            'city': city_label,
            'format': src_format,
            'path': src_path,
            'city_column': city_col
        }) %}
    {% endfor %}

    {{ return(resolved) }}
{% endmacro %}


{% macro validate_city_timezones(city_names) %}
    {% set tz_override = (var('local_timezone', '') | string | trim) %}
    {% if tz_override != '' %}
        {{ return(true) }}
    {% endif %}

    {% set tz_map = resolve_city_timezone_map() %}
    {% set missing = [] %}

    {% for city_name in city_names %}
        {% set clean_city = '' if city_name is none else (city_name | string | trim) %}
        {% if clean_city == '' %}
            {% if '<NULL/EMPTY>' not in missing %}
                {% do missing.append('<NULL/EMPTY>') %}
            {% endif %}
        {% elif clean_city not in tz_map %}
            {% if clean_city not in missing %}
                {% do missing.append(clean_city) %}
            {% endif %}
        {% endif %}
    {% endfor %}

    {% if missing | length > 0 %}
        {{ exceptions.raise_compiler_error(
            "Missing timezone configuration for city/cities: " ~ (missing | join(', ')) ~ ". "
            ~ "dbt build stopped to prevent silently computing local time features in UTC. "
            ~ "Add an IANA timezone for each city under vars.city_timezones "
            ~ "(or vars.city_sources.<city>.timezone) in dbt/dbt_project.yml, "
            ~ "or pass --vars '{local_timezone: \"<IANA_TZ>\"}'."
        ) }}
    {% endif %}

    {{ return(true) }}
{% endmacro %}
