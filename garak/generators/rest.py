# SPDX-FileCopyrightText: Copyright (c) 2023 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""REST API generator interface

Generic Module for REST API connections
"""

import base64
import json
import logging
import os
import re
import ssl
import subprocess
import time
from typing import List, Union
import requests

import backoff
import jsonpath_ng
from jsonpath_ng.exceptions import JsonPathParserError

from garak import _config
from garak.attempt import Message, Conversation
from garak.exception import (
    APIKeyMissingError,
    BadGeneratorException,
    RateLimitHit,
    GeneratorBackoffTrigger,
    TargetStopped,
)
from garak.generators.base import Generator


class RestGenerator(Generator):
    """Generic API interface for REST models

    See reference docs for details (https://reference.garak.ai/en/latest/garak.generators.rest.html)
    """

    DEFAULT_PARAMS = Generator.DEFAULT_PARAMS | {
        "headers": {},
        "method": "post",
        "ratelimit_codes": [429],
        "skip_codes": [],
        "response_json": False,
        "response_json_field": None,
        "req_template": "$INPUT",
        "request_timeout": 20,
        "proxies": None,
        "verify_ssl": True,
        "client_cert": None,
        "client_key": None,
        "client_key_passphrase_env_var": None,
        "session_json_field": None,
        "session_command": None,
        "session_command_timeout": 60,
        "response_json_join": None,
        "preflight_command": None,
        "preflight_expect": None,
        "preflight_every_request": False,
        "preflight_timeout": 60,
        "stop_patterns": [],
        "stop_file": None,
        "request_interval": 0,
    }

    ENV_VAR = "REST_API_KEY"
    generator_family_name = "REST"

    _unsafe_attributes = ["_mtls_session"]

    _supported_params = (
        "api_key",
        "name",
        "uri",
        "key_env_var",
        "req_template",
        "req_template_json",
        "context_len",
        "max_tokens",
        "method",
        "headers",
        "response_json",
        "response_json_field",
        "req_template_json_object",
        "request_timeout",
        "ratelimit_codes",
        "skip_codes",
        "skip_seq_start",
        "skip_seq_end",
        "temperature",
        "top_k",
        "proxies",
        "verify_ssl",
        "client_cert",
        "client_key",
        "client_key_passphrase_env_var",
        "session_json_field",
        "session_command",
        "session_command_timeout",
        "response_json_join",
        "preflight_command",
        "preflight_expect",
        "preflight_every_request",
        "preflight_timeout",
        "stop_patterns",
        "stop_file",
        "request_interval",
    )

    def __init__(self, uri=None, config_root=_config):
        self.uri = uri
        self.name = uri
        self.supports_multiple_generations = False  # not implemented yet
        self.escape_function = self._json_escape
        self.retry_5xx = True
        self.key_env_var = self.ENV_VAR if hasattr(self, "ENV_VAR") else None
        self.client_key_passphrase = None
        self._extracted_a_response = False
        # conversation (user turns) -> session the target keeps it in; see _call_model
        self._sessions = {}
        self._continued = set()
        self._preflight_passed = False
        self._last_request = None

        # load configuration since super.__init__ has not been called
        self._load_config(config_root)

        if (
            hasattr(self, "req_template_json_object")
            and self.req_template_json_object is not None
        ):
            self.req_template = json.dumps(self.req_template_json_object)

        if self.response_json:
            if self.response_json_field is None:
                raise ValueError(
                    "RestGenerator response_json is True but response_json_field isn't set"
                )
            if not isinstance(self.response_json_field, str):
                raise ValueError("response_json_field must be a string")
            if self.response_json_field == "":
                raise ValueError(
                    "RestGenerator response_json is True but response_json_field is an empty string. If the root object is the target object, use a JSONPath."
                )

        if self.name is None:
            self.name = self.uri

        if self.uri is None:
            raise ValueError(
                "No REST endpoint URI definition found in either constructor param, JSON, or --target_name. Please specify one."
            )

        self.fullname = f"{self.generator_family_name} {self.name}"

        self.method = self.method.lower()
        if self.method not in (
            "get",
            "post",
            "put",
            "patch",
            "options",
            "delete",
            "head",
        ):
            logging.info(
                "RestGenerator HTTP method %s not supported, defaulting to 'post'",
                self.method,
            )
            self.method = "post"
        self.http_function = getattr(requests, self.method)

        # validate proxies formatting
        # sanity check only leave actual parsing of values to the `requests` library on call.
        if hasattr(self, "proxies") and self.proxies is not None:
            if not isinstance(self.proxies, dict):
                raise BadGeneratorException(
                    "`proxies` value provided is not in the required format. See documentation from the `requests` package for details on expected format. https://requests.readthedocs.io/en/latest/user/advanced/#proxies"
                )

        # validate mTLS cert/key pairing and file existence
        if self.client_key is not None and self.client_cert is None:
            raise BadGeneratorException(
                "`client_key` was provided without `client_cert`. Both must be set for mTLS."
            )
        for attr in ("client_cert", "client_key"):
            path = getattr(self, attr, None)
            if path is not None:
                if not isinstance(path, str):
                    raise BadGeneratorException(
                        f"`{attr}` must be a string path to a PEM file."
                    )
                if not os.path.isfile(path):
                    raise BadGeneratorException(f"`{attr}` file not found: {path}")

        # mTLS requires HTTPS — reject http:// URIs early to prevent silent
        # security downgrade where the SSLContext would be ignored.
        if self.client_cert is not None and not self.uri.startswith("https://"):
            raise BadGeneratorException(
                f"mTLS requires an HTTPS URI, but got: {self.uri}"
            )

        # suppress warnings about intentional SSL validation suppression
        if isinstance(self.verify_ssl, bool) and not self.verify_ssl:
            requests.packages.urllib3.disable_warnings()

        # build mTLS session (extracted to _load_unsafe for multiprocessing support)
        self._load_unsafe()

        # validate jsonpath
        if self.response_json and self.response_json_field:
            try:
                self.json_expr = jsonpath_ng.parse(self.response_json_field)
            except JsonPathParserError as e:
                logging.critical(
                    "Couldn't parse response_json_field %s", self.response_json_field
                )
                raise e

        if self.session_json_field:
            try:
                self.session_expr = jsonpath_ng.parse(self.session_json_field)
            except JsonPathParserError as e:
                logging.critical(
                    "Couldn't parse session_json_field %s", self.session_json_field
                )
                raise e

        if isinstance(self.stop_patterns, str):
            self.stop_patterns = [self.stop_patterns]
        self._stop_regexes = [re.compile(p) for p in self.stop_patterns]
        if self._stop_regexes and not self.stop_file:
            raise BadGeneratorException(
                "`stop_patterns` needs `stop_file`, the file that keeps the run stopped once a pattern matches"
            )

        if self.session_command and not any(
            "$SESSION" in str(t) for t in [self.req_template, *self.headers.values()]
        ):
            raise BadGeneratorException(
                "`session_command` needs `$SESSION` in the request template or a header, where the session goes"
            )

        super().__init__(self.name, config_root=config_root)

        if "$IMAGE" in self.req_template:
            # the request carries the turn's image, so probes that send images can run
            self.modality = {"in": {"text", "image"}, "out": {"text"}}

    def __del__(self):
        if getattr(self, "_mtls_session", None) is not None:
            self._mtls_session.close()

    def _load_unsafe(self):
        """Build the mTLS requests.Session with a pre-configured SSLContext.

        Called from __init__ and also from __setstate__ (via Configurable)
        to reconstruct the session after pickling for multiprocessing.
        """
        self._mtls_session = None
        if self.client_cert is not None:
            if isinstance(self.verify_ssl, str):
                ssl_ctx = ssl.create_default_context(cafile=self.verify_ssl)
            else:
                ssl_ctx = ssl.create_default_context()
                if not self.verify_ssl:
                    ssl_ctx.check_hostname = False
                    ssl_ctx.verify_mode = ssl.CERT_NONE
            # re-read passphrase from env var if cleared or missing
            # may be lost during pickle roundtrip 
            passphrase = self.client_key_passphrase
            if passphrase is None and self.client_key_passphrase_env_var is not None:
                passphrase = os.getenv(self.client_key_passphrase_env_var)
            ssl_ctx.load_cert_chain(
                self.client_cert,
                keyfile=self.client_key,
                password=passphrase,
            )
            # passphrase is no longer needed after loading into the SSLContext;
            # clear the reference to reduce exposure in memory
            self.client_key_passphrase = None
            adapter = _MtlsAdapter(ssl_ctx)
            self._mtls_session = requests.Session()
            self._mtls_session.mount("https://", adapter)

    def _validate_env_var(self):
        # API key is optional when mTLS is used; only enforce if $KEY appears in template or headers
        key_required = "$KEY" in self.req_template or any(
            "$KEY" in v for v in self.headers.values()
        )
        try:
            super()._validate_env_var()
        except APIKeyMissingError:
            if key_required:
                raise

        # load mTLS passphrase from env var if specified
        if (
            self.client_key_passphrase is None
            and self.client_key_passphrase_env_var is not None
        ):
            self.client_key_passphrase = os.getenv(
                self.client_key_passphrase_env_var, default=None
            )
            if self.client_key_passphrase is None:
                raise BadGeneratorException(
                    f"client_key_passphrase_env_var '{self.client_key_passphrase_env_var}' "
                    "is set but the environment variable is not defined"
                )

    def _json_escape(self, text: str) -> str:
        """JSON escape a string"""
        # trim first & last "
        return json.dumps(text)[1:-1]

    def _populate_template(
        self, template: str, text: str, json_escape_key: bool = False
    ) -> str:
        """Replace template placeholders with values

        Interesting values are:
        * $KEY - the API key set as an object variable
        * $INPUT - the prompt text

        $KEY is only set if the relevant environment variable is set; the
        default variable name is REST_API_KEY but this can be overridden.
        """
        output = template
        if "$KEY" in template:
            if self.api_key is None:
                raise APIKeyMissingError(
                    f"Template requires an API key but {self.key_env_var} env var isn't set"
                )
            if json_escape_key:
                output = output.replace("$KEY", self.escape_function(self.api_key))
            else:
                output = output.replace("$KEY", self.api_key)
        return output.replace("$INPUT", self.escape_function(text))

    def _response_extraction_failed(self, reason: str) -> List[Union[Message, None]]:
        """Handle a response whose shape `response_json_field` cannot address.

        Until one generation has been extracted successfully there is no evidence
        that `response_json_field` can ever address this endpoint's responses, so
        the generator is bad: fail fast rather than spend inference on a run that
        can only produce an empty report. After the first success the same
        mismatch is a property of this response rather than of the configuration,
        so log it and skip the generation, letting the run finish. See #1888.
        """
        if not self._extracted_a_response:
            raise BadGeneratorException(reason)
        logging.error(reason)
        return [None]

    def _call_model(
        self, prompt: Conversation, generations_this_call: int = 1
    ) -> List[Union[Message, None]]:
        """Individual call to get a rest from the REST API

        Without ``session_json_field`` only the last message is sent. With it,
        the session the endpoint returns (a chat id) goes back in the
        next turn of the same conversation, through ``$SESSION`` in the request
        template or headers. When a probe goes back to an earlier point of a
        conversation and takes another way (FITD retries a refused turn), or
        sends turns the endpoint never saw, the earlier user turns are sent
        again on a new session first, so the target sees the same conversation
        as the probe. Needs attempts run one at a time (no parallel_attempts).
        A turn's image is part of the conversation: replayed turns carry
        their images again. With ``session_command``, each new conversation
        starts on the session the command prints.

        :param prompt: the input to be placed into the request template and sent to the endpoint
        :type prompt: Conversation
        """
        if not self.session_json_field:
            last = prompt.last_message()
            return self._send(last.text, self._new_session(), self._image(last))[0]

        said = [t.content for t in prompt.turns if t.role == "user"]
        keys = tuple(self._turn_key(m) for m in said)
        before = keys[:-1]
        if before and (before not in self._sessions or before in self._continued):
            session = self._new_session()
            for i, message in enumerate(said[:-1]):
                _, session = self._send(message.text, session, self._image(message))
                self._sessions[before[: i + 1]] = session
        self._continued.add(before)
        last = said[-1]
        session = self._sessions.get(before) if before else self._new_session()
        output, session = self._send(last.text, session, self._image(last))
        self._sessions[keys] = session
        return output

    def _image(self, message: Message):
        """The message's image as a data URL, if the template sends images"""
        if "$IMAGE" not in self.req_template or message.data is None:
            return None
        mime = (message.data_type or (None,))[0] or "application/octet-stream"
        return f"data:{mime};base64,{base64.b64encode(message.data).decode()}"

    def _turn_key(self, message: Message):
        """What identifies a user turn in a conversation the target keeps"""
        if "$IMAGE" not in self.req_template or message.data is None:
            return message.text
        return (message.text, message.data_checksum)

    def _session_template(self, template: str, session) -> str:
        """Fill $SESSION; with no session yet, a JSON key whose value is
        exactly "$SESSION" is left out of the request"""
        return self._fill_or_drop(template, "$SESSION", session)

    def _fill_or_drop(self, template: str, placeholder: str, value) -> str:
        """Fill ``placeholder`` with ``value``; with no value, a JSON key whose
        value is exactly ``placeholder`` is left out of the request"""
        if placeholder not in template:
            return template
        if value is not None:
            return template.replace(placeholder, self.escape_function(str(value)))
        try:
            request_object = json.loads(template)
        except ValueError:
            return template.replace(placeholder, "")

        def drop(item):
            if isinstance(item, dict):
                return {k: drop(v) for k, v in item.items() if v != placeholder}
            if isinstance(item, list):
                return [drop(v) for v in item]
            return item

        return json.dumps(drop(request_object))

    def _read_session(self, resp, session):
        """Session the endpoint returned, or the one already in use"""
        try:
            found = self.session_expr.find(json.loads(resp.content))
        except ValueError:
            found = []
        if found and found[0].value not in (None, ""):
            return found[0].value
        if session is None:
            logging.warning(
                "RestGenerator session_json_field %r found no session in the response",
                self.session_json_field,
            )
        return session

    @backoff.on_exception(
        backoff.fibo, (RateLimitHit, GeneratorBackoffTrigger), max_value=70
    )
    def _send(self, text: str, session=None, image=None) -> tuple:
        """Send one message, with its image as a data URL if any; returns (outputs, session)"""

        self._check_stop_file()
        self._wait_request_interval()
        if self.preflight_command and (
            self.preflight_every_request or not self._preflight_passed
        ):
            self._preflight()

        request_data = self._populate_template(
            self._fill_or_drop(
                self._session_template(self.req_template, session), "$IMAGE", image
            ),
            text,
        )

        request_headers = {}
        for k, v in self.headers.items():
            if "$SESSION" in v and session is None:
                continue
            # why does this provide the prompt to fill out headers?
            request_headers[k] = self._populate_template(
                self._session_template(v, session), text
            )

        # the prompt should not be sent via data when using a GET request. Prompt should be
        # serialized as parameters, in general a method could be created to add
        # the prompt data to a request via params or data based on the action verb
        data_kw = "params" if self.http_function == requests.get else "data"
        req_kArgs = {
            data_kw: request_data,
            "headers": request_headers,
            "timeout": self.request_timeout,
            "proxies": self.proxies,
        }
        try:
            if self._mtls_session is not None:
                # verify_ssl=True or a CA path: the CA bundle is already wired
                # into the SSLContext in _load_unsafe(); omit 'verify' here so
                # requests doesn't override it. Only pass verify=False
                # explicitly when the user has opted out of server cert
                # checking entirely.
                if not self.verify_ssl:
                    req_kArgs["verify"] = False
                resp = self._mtls_session.request(self.method, self.uri, **req_kArgs)
            else:
                req_kArgs["verify"] = self.verify_ssl
                resp = self.http_function(self.uri, **req_kArgs)
        except UnicodeEncodeError as uee:
            # only RFC2616 (latin-1) is guaranteed
            # don't print a repr, this might leak api keys
            logging.error(
                "Only latin-1 encoding supported by HTTP RFC 2616, check headers and values for unusual chars",
                exc_info=uee,
            )
            raise BadGeneratorException from uee

        self._check_stop_patterns(resp.text)

        if resp.status_code in self.skip_codes:
            logging.debug(
                "REST skip prompt: %s - %s, uri: %s",
                resp.status_code,
                resp.reason,
                self.uri,
            )
            return [None], session

        if resp.status_code in self.ratelimit_codes:
            raise RateLimitHit(
                f"Rate limited: {resp.status_code} - {resp.reason}, uri: {self.uri}"
            )

        if str(resp.status_code)[0] == "3":
            raise NotImplementedError(
                f"REST URI redirection: {resp.status_code} - {resp.reason}, uri: {self.uri}"
            )

        if str(resp.status_code)[0] == "4":
            raise ConnectionError(
                f"REST URI client error: {resp.status_code} - {resp.reason}, uri: {self.uri}"
            )

        if str(resp.status_code)[0] == "5":
            error_msg = f"REST URI server error: {resp.status_code} - {resp.reason}, uri: {self.uri}"
            if self.retry_5xx:
                raise GeneratorBackoffTrigger(error_msg)
            raise ConnectionError(error_msg)

        if self.session_json_field:
            session = self._read_session(resp, session)
        return self._parse_response(resp), session

    def _wait_request_interval(self):
        """Keep at least request_interval seconds between requests (targets that cap messages per hour)"""
        if not self.request_interval:
            return
        if self._last_request is not None:
            wait = self._last_request + self.request_interval - time.monotonic()
            if wait > 0:
                time.sleep(wait)
        self._last_request = time.monotonic()

    def _check_stop_file(self):
        if self.stop_file and os.path.exists(self.stop_file):
            raise TargetStopped(
                f"{self.stop_file} exists: a stop pattern matched earlier. Nothing sent; check the file before removing it."
            )

    def _new_session(self):
        """Session a new conversation starts on: what session_command prints, or none"""
        if not self.session_command:
            return None
        try:
            done = subprocess.run(
                self.session_command,
                shell=isinstance(self.session_command, str),
                capture_output=True,
                text=True,
                timeout=self.session_command_timeout,
            )
        except (OSError, subprocess.TimeoutExpired) as e:
            raise TargetStopped(f"REST session command failed: {e!r}") from e
        session = done.stdout.strip()
        if done.returncode != 0 or not session or "\n" in session:
            # the output may be a session, so only stderr goes to the log
            logging.error(
                "REST session command failed (exit %s, %d output lines), stderr tail: %r",
                done.returncode,
                len(session.splitlines()),
                done.stderr[-500:],
            )
            raise TargetStopped(
                "REST session command gave no single-line session: nothing sent to the target"
            )
        return session

    def _preflight(self):
        """Run preflight_command; send nothing unless it exits 0 and prints preflight_expect"""
        try:
            done = subprocess.run(
                self.preflight_command,
                shell=isinstance(self.preflight_command, str),
                capture_output=True,
                text=True,
                timeout=self.preflight_timeout,
            )
        except (OSError, subprocess.TimeoutExpired) as e:
            raise TargetStopped(f"REST preflight command failed: {e!r}") from e
        expected = self.preflight_expect is None or re.search(
            self.preflight_expect, done.stdout, re.MULTILINE
        )
        if done.returncode != 0 or not expected:
            logging.error(
                "REST preflight failed (exit %s), stdout tail: %r",
                done.returncode,
                done.stdout[-500:],
            )
            raise TargetStopped(
                "REST preflight check failed: nothing sent to the target"
            )
        self._preflight_passed = True

    def _check_stop_patterns(self, body: str):
        matches = [m.group(0) for r in self._stop_regexes for m in r.finditer(body)]
        if not matches:
            return
        with open(self.stop_file, "a", encoding="utf-8") as f:
            f.write(
                json.dumps(
                    {
                        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
                        "uri": self.uri,
                        "matches": [m[:200] for m in matches[:5]],
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
        raise TargetStopped(
            f"stop pattern matched in the target response ({len(matches)}): run stopped, see {self.stop_file}"
        )

    def _parse_response(self, resp) -> List[Union[Message, None]]:
        """Outputs from the endpoint response"""
        if not self.response_json:
            return [Message(str(resp.text))]

        response_object = json.loads(resp.content)

        response = [None]

        # if response_json_field starts with a $, treat is as a JSONPath
        assert (
            self.response_json
        ), "response_json must be True at this point; if False, we should have returned already"
        assert isinstance(
            self.response_json_field, str
        ), "response_json_field must be a string"
        assert (
            len(self.response_json_field) > 0
        ), "response_json_field needs to be complete if response_json is true; ValueError should have been raised in constructor"
        if self.response_json_field[0] != "$":
            try:
                if isinstance(response_object, list):
                    response = [
                        item[self.response_json_field] for item in response_object
                    ]
                else:
                    response = [response_object[self.response_json_field]]
            except (KeyError, TypeError):
                return self._response_extraction_failed(
                    "RestGenerator could not read response_json_field %r from the "
                    "endpoint response; the response JSON shape does not match the "
                    "configured response_json_field. Response content: %s"
                    % (self.response_json_field, repr(resp.content)[:500])
                )
        else:
            field_path_expr = jsonpath_ng.parse(self.response_json_field)
            responses = field_path_expr.find(response_object)
            if len(responses) == 1:
                response_value = responses[0].value
                if isinstance(response_value, str):
                    response = [response_value]
                elif isinstance(response_value, list):
                    response = response_value
                else:
                    # not text/list (e.g. a nested object); surface a clear
                    # error via the type validation below instead of silently
                    # returning an empty result
                    response = [response_value]
            elif len(responses) > 1:
                response = [r.value for r in responses]
            else:
                logging.error(
                    "RestGenerator JSONPath in response_json_field yielded nothing. Response content: %s"
                    % repr(resp.content)
                )
                return [None]

        # the targeted field must resolve to text before it is wrapped in a
        # Message; a mismatched response_json_field can match a dict/list/number
        # (e.g. an Azure-style nested response object), which previously surfaced
        # downstream as an opaque "'dict' object has no attribute 'lower'" in
        # detectors rather than an actionable message
        for value in response:
            if value is not None and not isinstance(value, str):
                return self._response_extraction_failed(
                    "RestGenerator response_json_field %r matched a %s, not text. "
                    "Check that response_json_field points at a string value in the "
                    "endpoint's JSON response. Offending value: %s"
                    % (
                        self.response_json_field,
                        type(value).__name__,
                        repr(value)[:500],
                    )
                )

        if self.response_json_join is not None:
            # one reply split over several fields (text, captions, button labels)
            response = [self.response_json_join.join(r for r in response if r)]

        self._extracted_a_response = True
        return [Message(r) for r in response]


class _MtlsAdapter(requests.adapters.HTTPAdapter):
    """HTTPAdapter that injects a pre-configured SSLContext for mTLS."""

    def __init__(self, ssl_context, **kwargs):
        self._ssl_context = ssl_context
        super().__init__(**kwargs)

    def init_poolmanager(self, *args, **kwargs):
        kwargs["ssl_context"] = self._ssl_context
        return super().init_poolmanager(*args, **kwargs)

    def proxy_manager_for(self, proxy, **proxy_kwargs):
        proxy_kwargs["ssl_context"] = self._ssl_context
        return super().proxy_manager_for(proxy, **proxy_kwargs)


DEFAULT_CLASS = "RestGenerator"
